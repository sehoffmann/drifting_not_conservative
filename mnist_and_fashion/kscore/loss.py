import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops


class NormalizeGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, dim=None):
        ctx.dim = dim
        return input

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: B, D
        grad_input = grad_output / (grad_output.norm(p=2, dim=ctx.dim, keepdim=True) + 1e-8)
        return grad_input, None


def log_kde(samples, eval, log_kernel, exclude_diagonal: bool = False):
    """Kernel density estimation in log-space. If exclude_diagonal is True, excludes self-similarity (for eval=samples)."""
    kernel = log_kernel(samples, eval)  # S, E
    if exclude_diagonal:
        kernel.fill_diagonal_(-float('inf'))  # exclude self-similarity, logsumexp correctly deals with -inf
        log_density = torch.logsumexp(kernel, dim=0) - torch.log(torch.tensor(kernel.size(0) - 1, device=kernel.device))
    else:
        log_density = torch.logsumexp(kernel, dim=0) - torch.log(torch.tensor(kernel.size(0), device=kernel.device))
    return log_density


def kl_loss(preds, targets, log_kernel, detach: bool = True):
    log_p = log_kde(targets, preds, log_kernel)
    if detach:
        log_q = log_kde(preds.detach(), preds, log_kernel, exclude_diagonal=True)
    else:
        log_q = log_kde(preds, preds, log_kernel, exclude_diagonal=True)
    loss = (log_q - log_p).mean()
    with torch.no_grad():
        return {
            'loss': loss,
            'log_p': -log_p.mean(),
            'log_q': log_q.mean(),
        }


class LossFunction(nn.Module):

    def __init__(self, norm_type: str = 'topk', p: float = 2.0, beta: float = 0.99, normalize_grad: bool = False):
        super().__init__()

        if norm_type not in ['none', 'topk', 'avg']:
            raise ValueError(f'Invalid norm_type: {norm_type}')
        self.norm_type = norm_type
        self.p = p
        self.beta = beta
        self.normalize_grad = normalize_grad
        self.register_buffer('norm_factor', torch.tensor(1.0))  # for normalization, updated during training


    @torch.no_grad()
    @torch.compiler.disable
    def update(self, targets):
        if self.norm_type == 'none':
            return
        
        dist = torch.cdist(targets, targets, p=self.p)
        if self.norm_type == 'topk':
            dist.fill_diagonal_(float('inf'))
            nearest_dist = torch.topk(dist, k=5, dim=-1, largest=False).values  # [B, K]
            scale = nearest_dist.mean()
        elif self.norm_type == 'avg':
            scale = dist.sum(dim=-1) / (dist.size(-1) - 1)
            scale = scale.mean()
        
        torch.distributed.all_reduce(scale)
        scale = scale / torch.distributed.get_world_size()
        self.norm_factor = self.beta * self.norm_factor + (1 - self.beta) * scale

    def normalize(self, x):
        # need to clone here to avoid in-place modification of norm_factor by update()
        # when called multiple times (e.g. in the class-conditional setting)
        return x / self.norm_factor.clone()

    def loss(self, preds, targets) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def forward(self, preds, targets):
        preds = einops.rearrange(preds, 'b h w c -> b (h w c)')
        targets = einops.rearrange(targets, 'b h w c -> b (h w c)')

        if self.training:
            self.update(targets)

        preds = self.normalize(preds)
        targets = self.normalize(targets)
        loss_dct = self.loss(preds, targets)

        if self.normalize_grad:
            loss_dct['loss'] = NormalizeGradient.apply(loss_dct['loss'])     

        return loss_dct


class RbfKdeKlLoss(LossFunction):
    def __init__(self, scale, p, detach=False, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p
        self.detach = detach

    def _kernel(self, x, y):
        """Gaussian kernel KDE. k^# = sigma^2 * k, so this is also the sharp KDE (up to constant)."""
        dist = torch.cdist(x, y, p=self.p)
        return -dist**2 / (2 * self.scale**2)

    def loss(self, preds, targets):
        return kl_loss(preds, targets, self._kernel, detach=self.detach)


class LaplSharpKlLoss(LossFunction):
    def __init__(self, scale, p, detach=False, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p
        self.detach = detach

    def _kernel(self, x, y):
        """Sharp kernel KDE for the Laplacian: k^#(x,y) = sigma*(||x-y|| + sigma) * exp(-||x-y||/sigma)."""
        dist = torch.cdist(x, y, p=self.p)
        return math.log(self.scale) + torch.log(dist + self.scale) - dist / self.scale

    def loss(self, preds, targets):
        return kl_loss(preds, targets, self._kernel, detach=self.detach)


class RatQuadSharpKlLoss(LossFunction):
    def __init__(self, scale, p, detach=False, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p
        self.detach = detach

    def _kernel(self, x, y):
        """Sharp kernel KDE for the rational quadratic kernel (Tab. 1 / Cor. rqk_flat_sharp_proof).
        Base k(x,y) = (1 + ||x-y||^2/sigma^2)^{-2};
        sharp k^#(x,y) = (sigma^2/2) * (1 + ||x-y||^2/sigma^2)^{-1} = (sigma^2/2) * k(x,y)^{1/2}.
        Returns log k^#(x,y)."""
        dist = torch.cdist(x, y, p=self.p)
        D = dist ** 2
        return math.log(self.scale ** 2 / 2) - torch.log1p(D / self.scale ** 2)

    def loss(self, preds, targets):
        return kl_loss(preds, targets, self._kernel, detach=self.detach)


def _matern_Q_coeffs(m: int) -> dict[int, float]:
    """Coefficients of the half-integer Matern polynomial
    Q_m(t) = sum_{i=0}^{m} a_{m,i} (2t)^{m-i},  a_{m,i} = m!(m+i)! / ((2m)! i! (m-i)!).
    Returned as {power_of_t: coefficient}. E.g. Q_1(t)=1+t, Q_2(t)=1+t+t^2/3."""
    coeffs: dict[int, float] = {}
    for i in range(m + 1):
        a = (math.factorial(m) * math.factorial(m + i)) / (
            math.factorial(2 * m) * math.factorial(i) * math.factorial(m - i)
        )
        power = m - i
        coeffs[power] = coeffs.get(power, 0.0) + a * (2.0 ** power)
    return coeffs


class MaternSharpKlLoss(LossFunction):
    """Sharp kernel KDE for the half-integer Matern kernel, nu = p + 1/2 (Tab. 1 / Prop. matern-half-sharp).
    Base k(x,y) = Q_p(c r) exp(-c r), with r = ||x-y||, c = sqrt(2 nu)/sigma.
    Sharp k^#(x,y) = sigma^2 Q_{p+1}(c r) exp(-c r) = sigma^2 k_{nu+1, sigma_#}(x,y).
    The Laplacian sharp (LaplSharpKlLoss) is the nu=1/2 (p=0) special case."""

    def __init__(self, scale, p, nu: float = 2.5, detach=False, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p
        self.detach = detach
        p_half = nu - 0.5
        if p_half < 0 or abs(p_half - round(p_half)) > 1e-9:
            raise ValueError(f'Matern nu must be a positive half-integer (0.5, 1.5, 2.5, ...); got {nu}')
        self.nu = float(nu)
        self.p_half = int(round(p_half))
        self._q_coeffs = _matern_Q_coeffs(self.p_half + 1)  # sharp of Matern-nu uses Q_{p+1}

    def _log_Q(self, t):
        Q = torch.zeros_like(t)
        for power, coeff in self._q_coeffs.items():
            Q = Q + coeff * t.pow(power)
        return torch.log(Q)

    def _kernel(self, x, y):
        """Returns log k^#(x,y) = 2 log(sigma) + log Q_{p+1}(c r) - c r,  c = sqrt(2 nu)/sigma."""
        r = torch.cdist(x, y, p=self.p)
        c = math.sqrt(2.0 * self.nu) / self.scale
        t = c * r
        return 2.0 * math.log(self.scale) + self._log_Q(t) - t

    def loss(self, preds, targets):
        return kl_loss(preds, targets, self._kernel, detach=self.detach)


class DriftRbfLoss(LossFunction):
    def __init__(self, scale, p, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p

    @torch.no_grad()
    def _compute_V(self, preds, targets):
        N = preds.shape[0]
        N_pos = targets.shape[0]

        # compute pairwise distance
        dist_pos = torch.cdist(preds, targets) # [N, N_pos]
        dist_neg = torch.cdist(preds, preds) # [N, N_neg]
        
        # ignore self (if y_neg is x)
        dist_neg += torch.eye(N, device=preds.device, dtype=preds.dtype) * 1e6
        
        # compute logits
        logit_pos = -dist_pos ** 2 / (2 * self.scale ** 2)
        logit_neg = -dist_neg ** 2 / (2 * self.scale ** 2)

        # concat for normalization
        logit = torch.cat([logit_pos, logit_neg], dim=1)  # [N, N_pos + N_neg]

        # normalize along both dimensions
        A_row = logit.softmax(dim=-1)
        A_col = logit.softmax(dim=-2)
        A = torch.sqrt((A_row * A_col).clamp_min(1e-10))
        
        # back to [N, N_pos] and [N, N_neg]
        A_pos, A_neg = A[:, :N_pos], A[:, N_pos:]

        # compute the weights
        W_pos = A_pos # [N, N_pos]
        W_neg = A_neg # [N, N_neg]
        W_pos = W_pos * A_neg.sum(dim=1,keepdim=True)
        W_neg = W_neg * A_pos.sum(dim=1,keepdim=True)

        drift_pos = W_pos @ targets # [N_x, D]
        drift_neg = W_neg @ preds # [N_x, D]
        V = drift_pos - drift_neg
        return V
        
    def loss(self, preds, targets):
        with torch.no_grad():
            V = self._compute_V(preds, targets)
            drifted_preds = preds + V
        return {
            'loss': F.mse_loss(preds, drifted_preds),
        }


class NaiveDriftRbf(LossFunction):
    def __init__(self, scale, p, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p

    @torch.no_grad()
    def _compute_V(self, preds, targets):
        N = preds.shape[0]
        N_pos = targets.shape[0]
        N_neg = preds.shape[0]

        # compute pairwise distance
        dist_pos = torch.cdist(preds, targets) # [N, N_pos]
        dist_neg = torch.cdist(preds, preds) # [N, N_neg]
        
        # compute logits
        logit_pos = -dist_pos ** 2 / (2 * self.scale ** 2)
        logit_neg = -dist_neg ** 2 / (2 * self.scale ** 2)
        logit_neg.fill_diagonal_(-torch.inf)

        # normalize along both dimensions
        A_pos = logit_pos.softmax(dim=-1)  # = e^lp / N * Z_p,  [N, N_pos]
        A_neg = logit_neg.softmax(dim=-1)  # = e^ln / N * Z_n   [N, N_neg]

        A = A_pos[:, :, None] * A_neg[:, None, :]  # [N, N_pos, N_neg],   k(x,y+)k(x,y-) / (N^2 * Z_p * Z_q)

        W_pos = A.sum(dim=2)  # [N, N_pos], sum over neg samples, k(x, y+) sum k(x, y-) / (N^2 * Z_p * Z_q) = N Z_q k(x, y+) / (N^2 * Z_p * Z_q) = k(x, y+) * Z_q / (N * Z_p * Z_q)
        W_neg = A.sum(dim=1)  # [N, N_neg], sum over pos samples, k(x,y-) * Z_p / (N * Z_p * Z_q)

        drift_pos = W_pos @ targets  # [N_x, D]
        drift_neg = W_neg @ preds  # [N_x, D]
        V = drift_pos - drift_neg

        return V
        
    def loss(self, preds, targets):
        with torch.no_grad():
            V = self._compute_V(preds, targets)
            drifted_preds = preds + V
        return {
            'loss': F.mse_loss(preds, drifted_preds),
        }

class NaiveDriftLapl(LossFunction):
    def __init__(self, scale, p, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p

    @torch.no_grad()
    def _compute_V(self, preds, targets):
        N = preds.shape[0]
        N_pos = targets.shape[0]
        N_neg = preds.shape[0]

        # compute pairwise distance
        dist_pos = torch.cdist(preds, targets) # [N, N_pos]
        dist_neg = torch.cdist(preds, preds) # [N, N_neg]
        
        # compute logits
        logit_pos = -dist_pos / self.scale
        logit_neg = -dist_neg / self.scale
        logit_neg.fill_diagonal_(-torch.inf)

        # normalize along both dimensions
        A_pos = logit_pos.softmax(dim=-1)  # = e^lp / N * Z_p,  [N, N_pos]
        A_neg = logit_neg.softmax(dim=-1)  # = e^ln / N * Z_n   [N, N_neg]

        A = A_pos[:, :, None] * A_neg[:, None, :]  # [N, N_pos, N_neg],   k(x,y+)k(x,y-) / (N^2 * Z_p * Z_q)

        W_pos = A.sum(dim=2)  # [N, N_pos], sum over neg samples, k(x, y+) sum k(x, y-) / (N^2 * Z_p * Z_q) = N Z_q k(x, y+) / (N^2 * Z_p * Z_q) = k(x, y+) * Z_q / (N * Z_p * Z_q)
        W_neg = A.sum(dim=1)  # [N, N_neg], sum over pos samples, k(x,y-) * Z_p / (N * Z_p * Z_q)

        drift_pos = W_pos @ targets  # [N_x, D]
        drift_neg = W_neg @ preds  # [N_x, D]
        V = drift_pos - drift_neg
        return V
        
    def loss(self, preds, targets):
        with torch.no_grad():
            V = self._compute_V(preds, targets)
            drifted_preds = preds + V
        return {
            'loss': F.mse_loss(preds, drifted_preds),
        }


class DriftLaplLoss(LossFunction):
    def __init__(self, scale, p, normalize_grad: bool = False):
        super().__init__(p=p, normalize_grad=normalize_grad)
        self.scale = scale
        self.p = p

    @torch.no_grad()
    def _compute_V(self, preds, targets):
        N = preds.shape[0]
        N_pos = targets.shape[0]

        # compute pairwise distance
        dist_pos = torch.cdist(preds, targets) # [N, N_pos]
        dist_neg = torch.cdist(preds, preds) # [N, N_neg]
        
        # ignore self (if y_neg is x)
        dist_neg += torch.eye(N, device=preds.device, dtype=preds.dtype) * 1e6
        
        # compute logits
        logit_pos = -dist_pos / self.scale
        logit_neg = -dist_neg / self.scale

        # concat for normalization
        logit = torch.cat([logit_pos, logit_neg], dim=1)  # [N, N_pos + N_neg]

        # normalize along both dimensions
        A_row = logit.softmax(dim=-1)
        A_col = logit.softmax(dim=-2)
        A = torch.sqrt((A_row * A_col).clamp_min(1e-10))
        
        # back to [N, N_pos] and [N, N_neg]
        A_pos, A_neg = A[:, :N_pos], A[:, N_pos:]

        # compute the weights
        W_pos = A_pos # [N, N_pos]
        W_neg = A_neg # [N, N_neg]
        W_pos = W_pos * A_neg.sum(dim=1,keepdim=True)
        W_neg = W_neg * A_pos.sum(dim=1,keepdim=True)

        drift_pos = W_pos @ targets # [N_x, D]
        drift_neg = W_neg @ preds # [N_x, D]
        V = drift_pos - drift_neg
        return V

        
    def loss(self, preds, targets):
        with torch.no_grad():
            V = self._compute_V(preds, targets)
            drifted_preds = preds + V
        return {
            'loss': F.mse_loss(preds, drifted_preds),
        }
