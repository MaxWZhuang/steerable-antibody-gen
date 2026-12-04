"""Observation heads for ordinal, continuous and enrichment measurements.

Ordinal labels use a cumulative-logit model with ordered thresholds and log-space
bin probabilities. Continuous measurements use a Gaussian likelihood with a
per-assay noise scale and optional censoring intervals. Enrichment observations
use within-assay pairwise comparisons. An empty loss remains differentiable and
an accumulator records the number of eligible examples for each head.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch

from ..experiments.her2_runtime import require

#: The measurement kinds a head may be asked for.
KIND_ORDINAL = "ordinal"
KIND_INTERVAL = "interval"
KIND_POINT = "point"
KIND_ENRICHMENT = "enrichment"
KINDS = (KIND_ORDINAL, KIND_INTERVAL, KIND_POINT, KIND_ENRICHMENT)

#: Floor on the learned observation scale, in the units of the qualified value.
#: Not a tuned hyperparameter: it stops the interval likelihood from driving
#: ``s -> 0`` on a source whose replicate spread is genuinely zero because it was
#: reported once.
MIN_OBSERVATION_SCALE = 1e-3
#: The same floor in log space, so it can be applied BEFORE exponentiation: ``exp(-1000)``
#: is exactly zero in float32, and a floor applied afterwards can only see the zero.
LOG_MIN_OBSERVATION_SCALE = math.log(MIN_OBSERVATION_SCALE)


def _floor(values, minimum):
    """``max(values, minimum)`` whose gradient passes AT the floor on every torch version.

    ``clamp_min`` changed between releases: torch 2.7 passes the gradient when the input equals the
    bound, torch 2.15 drops it, so a scale sitting exactly on ``MIN_OBSERVATION_SCALE`` had a scale
    gradient on one version and none on the other. Only a value strictly below the floor is replaced;
    a NaN is not, so it propagates as it does through ``clamp_min``.
    """
    return torch.where(values < minimum, minimum, values)


def differentiable_zero(reference):
    """A zero that still carries a gradient path back to ``reference``.

    ``torch.zeros_like(x)`` is the wrong answer: it detaches. An epoch in which a
    head has no eligible rows must contribute exactly zero loss *and* leave the
    parameters connected, or the very first all-masked microbatch turns the head
    into a silent no-op for the rest of training.
    """
    return reference.sum() * 0.0


def _log_ndtr(value):
    # PyTorch's log_ndtr backward subtracts two nearly equal squared-tail
    # terms. Evaluate the Mills expansion directly where its omitted term is
    # below 1e-10 and the cancellation can dominate the location gradient.
    tail = value < -32
    result = torch.empty_like(value)
    result[~tail] = torch.special.log_ndtr(value[~tail])
    z = -value[tail]
    inv = z.reciprocal().square()
    correction = inv * (-1 + inv * (3 + inv * (-15 + 105 * inv)))
    result[tail] = -0.5 * z.square() - z.log() - 0.5 * math.log(2*math.pi) + correction.log1p()
    return result


def _full_precision_scope(device):
    """Disable autocast on ``device`` for the enclosed block.

    The ordinal log-probabilities are tails of a sigmoid: in fp16 ``sigmoid(-12)``
    is already subnormal, so a half-precision pass would reintroduce exactly the
    rounding the log-space formulation exists to avoid.
    """
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    if device.type == "mps" and torch.amp.is_autocast_available("mps"):
        # MPS autocast exists in this torch, so an enclosing ``torch.autocast("mps")`` is real and must be switched off
        # here too. Where it does not exist there is nothing to disable, and the capability check says so up front
        # (a blanket ``except`` around the constructor could leave an active scope enabled).
        return torch.autocast(device_type="mps", enabled=False)
    return contextlib.nullcontext()


def _supports_float64(device):
    """Whether likelihood arithmetic may be formed in float64 on ``device`` (MPS has no float64)."""
    return device.type != "mps"


# 32-point Gauss-Legendre rule, positive half (the rule is symmetric). Generated once by Newton
# iteration on P_32 at 50 digits and rounded to float64; NumPy's own ``leggauss`` weights carry a
# relative error up to 5e-14, which would be the accuracy floor of everything built on them.
_GL32_NODES = (
    0.04830766568773832, 0.1444719615827965, 0.23928736225213706, 0.33186860228212767,
    0.42135127613063533, 0.5068999089322294, 0.5877157572407623, 0.6630442669302152,
    0.7321821187402897, 0.7944837959679424, 0.84936761373257, 0.8963211557660521,
    0.9349060759377397, 0.9647622555875064, 0.9856115115452684, 0.9972638618494816,
)
_GL32_WEIGHTS = (
    0.0965400885147278, 0.09563872007927486, 0.09384439908080457, 0.09117387869576389,
    0.08765209300440381, 0.08331192422694675, 0.07819389578707031, 0.0723457941088485,
    0.06582222277636185, 0.058684093478535544, 0.050998059262376175, 0.04283589802222668,
    0.03427386291302143, 0.02539206530926206, 0.01627439473090567, 0.007018610009470096,
)
_GL_CACHE = {}


def _gauss_legendre(dtype, device):
    """``(x, w)`` of the full 32-point rule on [-1, 1] as tensors, cached per dtype and device."""
    key = (dtype, str(device))
    if key not in _GL_CACHE:
        half_x = torch.tensor(_GL32_NODES, dtype=torch.float64)
        half_w = torch.tensor(_GL32_WEIGHTS, dtype=torch.float64)
        x = torch.cat([-half_x.flip(0), half_x]).to(dtype=dtype, device=device)
        w = torch.cat([half_w.flip(0), half_w]).to(dtype=dtype, device=device)
        _GL_CACHE[key] = (x, w)
    return _GL_CACHE[key]


#: Widest straddling interval integrated directly. Narrower than this the erf form's mu gradient,
#: phi(a) - phi(b), cancels two O(1) terms; wider, the erf sum is well conditioned.
_STRADDLE_QUADRATURE_WIDTH = 1.0
#: Beyond ``s = 40`` the deep-tail integrand ``exp(-s - ...)`` is below 4.3e-18 of its peak.
_DEEP_TAIL_CUTOFF = 40.0
#: Panel edges in ``s`` for the deep-tail rule. One 32-point panel over [0, 40] resolves
#: ``exp(-s)`` only to ~2.5e-14; three panels reach the float64 representation floor.
_DEEP_TAIL_PANELS = (4.0, 16.0)


def _log_tail_integral(c, w):
    """``log J``, ``J = integral_0^w exp(-c u - u^2/2) du``, for ``c >= 0`` and ``w > 0``.

    This is the interval probability of a one-sided finite interval with the closer standardized
    endpoint at ``c`` and standardized width ``w``, with ``phi(c)`` factored out::

        log P = -c^2/2 - log(2 pi)/2 + log J

    It never subtracts the two endpoints or their log-CDFs, so the width survives however deep
    the tail is. For ``c * w > 1`` the substitution ``s = c u`` turns the integrand into
    ``exp(-s - s^2 / (2 c^2)) / c``, which is integrated over ``[0, min(c w, 40)]`` in three
    Gauss-Legendre panels; otherwise ``u`` is integrated directly over ``[0, w]``. Rows are
    selected BEFORE each branch (never computed everywhere and masked afterwards), so an
    undefined derivative in a branch a row does not use cannot reach that row's gradient.
    """
    out = torch.empty_like(c)
    x, weights = _gauss_legendre(c.dtype, c.device)
    deep = c * w > 1.0
    if bool(deep.any()):
        cd, wd = c[deep], w[deep]
        top = torch.clamp(cd * wd, max=_DEEP_TAIL_CUTOFF)
        edges = (0.0, *_DEEP_TAIL_PANELS)
        total = torch.zeros_like(cd)
        for index, lower_edge in enumerate(edges):
            upper_edge = edges[index + 1] if index + 1 < len(edges) else None
            # Where the row ends exactly on an edge, the panel that ENDS there takes the derivative of
            # ``top`` and the next panel, which has not started, has span and derivative zero. ``clamp``
            # and ``clamp_min`` pass the gradient at equality on torch 2.7 (not on 2.15), so a row at
            # ``c * w = 4`` (or 16) counted its boundary integrand twice on one version and not the other;
            # selecting with ``where`` makes the ownership explicit and the same on both.
            panel_top = top if upper_edge is None else torch.where(
                top <= upper_edge, top, torch.full_like(top, upper_edge))
            span = torch.where(panel_top > lower_edge, panel_top - lower_edge, torch.zeros_like(panel_top))
            s = lower_edge + 0.5 * span.unsqueeze(1) * (x + 1.0)
            integrand = torch.exp(-s - s.square() / (2.0 * cd.square()).unsqueeze(1))
            total = total + (0.5 * span.unsqueeze(1) * weights * integrand).sum(1)
        out[deep] = torch.log(total / cd)
    shallow = ~deep
    if bool(shallow.any()):
        cs, ws = c[shallow], w[shallow]
        u = 0.5 * ws.unsqueeze(1) * (x + 1.0)
        integrand = torch.exp(-cs.unsqueeze(1) * u - 0.5 * u.square())
        out[shallow] = torch.log((0.5 * ws.unsqueeze(1) * weights * integrand).sum(1))
    return out


def interval_log_probability(mu, scale, lower, upper, *, finite_lower, finite_upper):
    """``log P(lower <= Y <= upper)`` for ``Y ~ Normal(mu, scale)``, stably.

    Every observation kind goes through this one function, so a source cannot get a different
    noise model merely by being uncensored:

    * both bounds open -- probability one, ``log P = 0`` (still differentiable);
    * ``upper`` open -- right-censored, ``log_ndtr(-a)``;
    * ``lower`` open -- left-censored, ``log_ndtr(b)``;
    * bounds equal -- an exact point, the Gaussian log density;
    * both finite and distinct -- the interval mass, by the first rule below that applies, where
      ``a``, ``b`` are the standardized endpoints, ``w = (upper - lower) / scale`` is formed from
      the RAW bounds (never from ``b - a``), and ``c = min(|a|, |b|)`` for a one-sided interval:

      1. **straddles the mean** (``a < 0 < b``): ``log(erf(b/sqrt2)/2 + erf(-a/sqrt2)/2)``, a sum
         of positive terms, so nothing cancels however narrow;
      2. **one-sided and deep or narrow** (``c >= 1`` or ``w <= 1``): the quadrature of
         :func:`_log_tail_integral`. A midpoint-density rule fails here in a way that depends on
         BOTH width and depth, and a two-CDF difference loses the whole width once ``a`` and ``b``
         round together (``mu = 1e4, sigma = 1e-3, [0, 5e-13]`` is such a case);
      3. **one-sided, shallow and wide** (``c < 1`` and ``w > 1``): the two-branch log difference
         of CDFs, which is well conditioned because both terms are O(1).

    Rows are partitioned before any expression with an undefined derivative is evaluated.

    **MPS.** The Apple backend has no float64 and no ``torch.special.log_ndtr``, so this
    likelihood cannot be formed there at the precision it needs (or, as shipped before, at all).
    It is a small per-row quantity, so for an MPS input it is evaluated on the CPU at float32 or wider
    (float64 whenever the CPU has it) and the result is brought back as FLOAT32, the widest dtype MPS
    holds and never narrower than float32 even for half-precision inputs; autograd flows through both
    transfers. Bounds and flags may live on the host, and a float64 bound keeps its width into the CPU
    evaluation. Elsewhere the side tensors are moved to ``mu``'s device before they are widened.

    ``finite_lower`` / ``finite_upper`` are boolean tensors: an integer ``1`` is not "this bound is
    finite", and bitwise ``&`` on integers would quietly compute something else.
    """
    for flag_name, flag in (("finite_lower", finite_lower), ("finite_upper", finite_upper)):
        require(isinstance(flag, torch.Tensor) and flag.dtype == torch.bool,
                f"{flag_name} must be a boolean tensor, got {getattr(flag, 'dtype', type(flag).__name__)}")
    if mu.device.type == "mps":
        cpu = torch.device("cpu")
        moved = interval_log_probability(
            mu.to(cpu), scale.to(cpu), lower.to(cpu), upper.to(cpu),
            finite_lower=finite_lower.to(cpu), finite_upper=finite_upper.to(cpu))
        # A supported dtype for the transfer, never narrower than float32: the CPU result is already at
        # least that wide, and an fp16 result would turn a finite log likelihood of -115199 into -inf.
        # MPS has no float64, so a wider result would be refused by the transfer itself.
        transfer = torch.float32 if moved.dtype == torch.float64 else torch.promote_types(moved.dtype, torch.float32)
        # Cast on the CPU, THEN move: ``.to(device=..., dtype=...)`` is one op whose gradient is also one op, and that
        # backward would widen the gradient to float64 on the MPS side, which cannot hold it.
        return moved.to(transfer).to(mu.device)
    dtype = torch.float32
    for tensor in (mu, scale, lower, upper):
        dtype = torch.promote_types(dtype, tensor.dtype)
    with _full_precision_scope(mu.device):
        work_dtype = torch.float64 if _supports_float64(mu.device) else dtype
        # Transfer to the compute device first, THEN widen: an accelerator tensor cannot always be widened where it
        # lives (MPS has no float64), and ``broadcast_tensors`` refuses operands on two devices.
        # Two steps, not ``.to(device=..., dtype=...)``: that one op converts on the SOURCE device first (and its
        # gradient does the reverse), which is exactly the float64-on-MPS failure.
        def place(tensor):
            return tensor.to(mu.device).to(work_dtype)
        mu, scale, lower, upper, finite_lower, finite_upper = torch.broadcast_tensors(
            place(mu), place(scale), place(lower), place(upper), finite_lower.to(mu.device), finite_upper.to(mu.device))
        require(torch.isfinite(mu).all() and torch.isfinite(scale).all() and (scale > 0).all(),
                "A Gaussian needs finite means and positive finite scales")
        require(torch.isfinite(lower[finite_lower]).all() and torch.isfinite(upper[finite_upper]).all(),
                "A bound marked finite must have a finite value")
        scale = _floor(scale, MIN_OBSERVATION_SCALE)
        both = finite_lower & finite_upper
        require((lower[both] <= upper[both]).all(), "Inverted observation interval")
        out = mu * 0.0 + scale * 0.0                      # fully open rows: log 1, still connected
        right = finite_lower & ~finite_upper
        left = finite_upper & ~finite_lower
        out[right] = _log_ndtr((mu[right] - lower[right]) / scale[right])
        out[left] = _log_ndtr((upper[left] - mu[left]) / scale[left])
        point = both & (lower == upper)
        z = (lower[point] - mu[point]) / scale[point]
        log_normalizer = 0.5 * math.log(2.0 * math.pi)
        out[point] = -0.5 * z.square() - scale[point].log() - log_normalizer

        interval = both & (lower < upper)
        if bool(interval.any()):
            m, s = mu[interval], scale[interval]
            a = (lower[interval] - m) / s
            b = (upper[interval] - m) / s
            width = (upper[interval] - lower[interval]) / s   # from the raw bounds, before centering
            log_mass = torch.empty_like(a)
            one_sided = (a >= 0) | (b <= 0)
            quadrature = one_sided & ((torch.minimum(a.abs(), b.abs()) >= 1.0) | (width <= 1.0))
            cdf_difference = one_sided & ~quadrature
            straddle = ~one_sided
            centered = straddle & (width <= _STRADDLE_QUADRATURE_WIDTH)
            erf_sum = straddle & ~centered
            if bool(centered.any()):
                # Integrate the density about the interval's own centre. The erf form's mu
                # gradient is phi(a) - phi(b), two O(1) terms that cancel for a narrow interval
                # (true size ~ the standardized midpoint); here every term is already small.
                x, nodes_w = _gauss_legendre(a.dtype, a.device)
                half = 0.5 * width[centered]
                # The standardised midpoint, from the two standardised endpoints. The sum of the RAW
                # endpoints rounds away the interval's offset from the mean when the interval is tiny
                # next to ``mu`` (``mu = 1e11`` and a few ulp of width gave a location gradient of ~0).
                centre = 0.5 * (a[centered] + b[centered])
                points = centre.unsqueeze(1) + half.unsqueeze(1) * x
                log_mass[centered] = (torch.log(half) - log_normalizer + torch.log(
                    (nodes_w * torch.exp(-0.5 * points.square())).sum(1)))
            if bool(erf_sum.any()):
                root_two = math.sqrt(2.0)
                log_mass[erf_sum] = torch.log(0.5 * (torch.special.erf(b[erf_sum] / root_two)
                                                     + torch.special.erf(-a[erf_sum] / root_two)))
            if bool(quadrature.any()):
                closer = torch.where(a[quadrature] >= 0, a[quadrature], -b[quadrature])
                log_mass[quadrature] = (-0.5 * closer.square() - log_normalizer
                                        + _log_tail_integral(closer, width[quadrature]))
            if bool(cdf_difference.any()):
                near = torch.where(a[cdf_difference] >= 0, a[cdf_difference], -b[cdf_difference])
                big = _log_ndtr(-near)
                small = _log_ndtr(-(near + width[cdf_difference]))
                log_mass[cdf_difference] = big + torch.log(-torch.expm1(small - big))
            out[interval] = log_mass
        return out.to(dtype)


def _validated_weights(mask, rows, *, name="mask"):
    """Per-entry weights as a floating tensor: finite, nonnegative, one per entry.

    ``mask`` is a weight, not a flag. A boolean mask is accepted as 0/1 weights. NaN, infinity
    and negative values are refused rather than interpreted, because ``NaN > 0`` is false and an
    entry with a NaN weight would be silently treated as absent.
    """
    weights = torch.as_tensor(mask)
    require(weights.dim() == 1 and weights.shape[0] == rows,
            f"{name} needs one weight per entry: expected {rows}, got shape {tuple(weights.shape)}")
    if weights.dtype == torch.bool:
        weights = weights.to(torch.float32)
    require(weights.is_floating_point() or weights.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8),
            f"{name} must be numeric weights, got dtype {weights.dtype}")
    weights = weights.to(torch.float32) if not weights.is_floating_point() else weights
    require(bool(torch.isfinite(weights).all()) and bool((weights >= 0).all()),
            f"Invalid {name}: weights must be finite and nonnegative")
    return weights


_INTEGRAL_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _index_vector(values, rows, *, name):
    """``values`` as a one-dimensional integral tensor with one entry per row (``rows`` or any length).

    Booleans, floats and complex numbers are refused rather than coerced: ``True`` is not assay 1, and
    ``torch.tensor([0.9]).long()`` is not assay 0. A Python list is inspected element by element for the
    same reason (``[0, True]`` is silently ``[0, 1]`` once it is a tensor). A NumPy boolean is a boolean too:
    ``[0, np.bool_(True)]`` is refused HERE with this message rather than reaching ``torch.as_tensor``, which
    raises a bare ``TypeError`` on some NumPy versions and may promote it silently on others. Only the VECTOR is
    judged here; the values of rows that carry no weight are unused placeholders and are never looked at.
    """
    if isinstance(values, (list, tuple)):
        require(not any(isinstance(value, (bool, np.bool_)) for value in values),
                f"{name} must hold integers, not booleans")
    tensor = torch.as_tensor(values)
    require(tensor.dim() == 1,
            f"{name} must be an aligned one-dimensional vector, got shape {tuple(tensor.shape)}")
    require(tensor.dtype in _INTEGRAL_DTYPES, f"{name} must hold integers, got dtype {tensor.dtype}")
    if rows is not None:
        require(tensor.shape[0] == rows,
                f"{name} needs one entry per row: expected {rows}, got {tuple(tensor.shape)}")
    return tensor


def _aligned(tensor, rows, *, name):
    tensor = torch.as_tensor(tensor)
    require(tensor.dim() == 1 and tensor.shape[0] == rows,
            f"{name} must be an aligned one-dimensional vector of {rows} entries, got {tuple(tensor.shape)}")
    return tensor


def _flag_vector(flags, rows, *, name):
    """``flags`` as an aligned one-dimensional BOOLEAN vector: an integer 1 is not a flag.

    A Python list or tuple is judged by its ELEMENTS and built as a boolean tensor, because ``torch.as_tensor`` decides
    for itself what an empty list is (float32: it would refuse a valid empty batch) and raises a bare ``TypeError`` on
    a list of NumPy booleans."""
    if isinstance(flags, (list, tuple)):
        require(all(isinstance(flag, (bool, np.bool_)) for flag in flags), f"{name} must hold booleans")
        flags = torch.tensor([bool(flag) for flag in flags], dtype=torch.bool)
    flags = _aligned(flags, rows, name=name)
    require(flags.dtype == torch.bool, f"{name} must be a boolean vector, got dtype {flags.dtype}")
    return flags


def _where(tensor, active):
    """``tensor`` restricted to the active rows, with the Boolean mask on the device the tensor lives on."""
    return tensor[active.to(tensor.device)]


def _weighted_mean(values, weights):
    """``sum(w v) / sum(w)`` with the sum accumulated in float64 wherever the device has it.

    The mean is over the ACTIVE weight sum, so fractional weights that add to less than one (twelve
    weights of 1/12, or a single 0.25) are not shrunk by a divisor floored at one. Accumulating in
    float64 keeps an fp16/bf16 representation, or an AMP region, from deciding the last digits of
    a loss that was computed in float32. Where float64 is unavailable (MPS) the sum is still formed in
    at least float32: a half-precision running sum overflows at 65504 and rounds long before that.
    """
    work = torch.float64 if _supports_float64(values.device) else torch.promote_types(values.dtype, torch.float32)
    w = weights.to(device=values.device, dtype=work)
    return ((values.to(work) * w).sum() / w.sum()).to(values.dtype)


class ObservationHeads(torch.nn.Module):
    """One shared trunk projection plus the per-kind likelihoods.

    The projection is shared so the *representation* is what the auxiliary losses
    teach; the per-assay scale and the ordinal thresholds are the only per-source
    parameters. A per-assay *predictor* would let each source fit its own function
    and would make transfer untestable.
    """

    def __init__(self, hidden_size, *, assays, ordinal_classes=3, width=256):
        super().__init__()
        assays = tuple(assays)
        require(assays, "The observation heads need at least one enrolled assay")
        require(int(ordinal_classes) >= 2, "An ordinal head needs at least two classes")
        self.assays = assays
        self.assay_index = {name: position for position, name in enumerate(assays)}
        self.ordinal_classes = int(ordinal_classes)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(int(hidden_size), int(width)), torch.nn.GELU(),
            torch.nn.LayerNorm(int(width)))
        self.score = torch.nn.Linear(int(width), 1)
        # Ordinal thresholds: the first is free, each subsequent one is the previous
        # plus softplus(delta), strictly increasing in exact arithmetic. The loss
        # below also handles gaps smaller than representable threshold spacing.
        self.threshold_base = torch.nn.Parameter(torch.zeros(1))
        self.threshold_deltas = torch.nn.Parameter(torch.zeros(max(0, self.ordinal_classes - 2)))
        self.log_scale = torch.nn.Parameter(torch.zeros(len(assays)))

    def thresholds(self, dtype=None):
        """``(K-1,)`` cumulative-logit cut points ``theta_k = theta_0 + sum softplus(d_i)``.

        Strictly increasing in exact arithmetic, because every ``softplus(d)`` is
        positive. As *stored floats* they are only non-decreasing: once
        ``softplus(d)`` falls below the spacing of floats near ``theta`` (for
        example ``theta_0 = 8`` and ``d = -40``) two adjacent cut points round to
        the same number. Nothing downstream may rely on strict inequality between
        the returned values; :meth:`ordinal_log_probabilities` reads the gap from
        ``d`` itself, so a collapsed pair still gets its true, tiny probability.

        ``dtype`` computes the cut points in that dtype instead of the parameters'.
        """
        base, deltas = self.threshold_base, self.threshold_deltas
        if dtype is not None:
            base, deltas = base.to(dtype), deltas.to(dtype)
        steps = torch.nn.functional.softplus(deltas)
        return base + torch.cat(
            [torch.zeros(1, device=steps.device, dtype=steps.dtype), torch.cumsum(steps, 0)])[
            :self.ordinal_classes - 1]

    def latent(self, representation):
        """``(B,)`` the shared scalar every kind reads. Higher means stronger."""
        return self.score(self.trunk(representation)).squeeze(-1)

    def assay_scale(self, assay_indices):
        """The learned noise scale per assay, floored in log space before exponentiation."""
        return torch.exp(_floor(self.log_scale.index_select(0, assay_indices), LOG_MIN_OBSERVATION_SCALE))

    # -- likelihoods -------------------------------------------------------
    def ordinal_log_probabilities(self, latent):
        """``(B, K)`` ``log P(y = k | latent)`` of the cumulative-logit model, stably.

        With ``z_k = theta_k - f``, ``P(y <= k) = sigmoid(z_k)`` and the class
        probabilities are differences of consecutive cumulatives. Forming that
        difference in probability space is wrong at both ends: two sigmoids that
        both round to 1 (or 0) subtract to exactly 0, and a clamp that rescues the
        log also zeroes its gradient, so a confidently wrong row stops learning.
        Everything here stays in log space instead:

        * the two end bins are single tails, ``logsigmoid(z_0)`` and
          ``logsigmoid(-z_{K-2})``;
        * an interior bin ``k`` has the exact factorisation, for
          ``gap = theta_k - theta_{k-1} = softplus(d)``::

              sigmoid(b) - sigmoid(a) = sigmoid(b) * sigmoid(-a) * (1 - exp(-gap))
                                      = sigmoid(b) * sigmoid(-a) * sigmoid(d)

          so ``log P = logsigmoid(theta_k - f) + logsigmoid(f - theta_{k-1})
          + logsigmoid(d)``. The width term uses the delta ``d`` that *defines* the
          gap. It is never recovered as ``theta_k - theta_{k-1}`` (which has
          collapsed to 0 when the gap is below the float spacing at ``theta``) and
          never as a log of rounded cumulatives;
        * no minimum gap is imposed. ``K = 2`` has no interior bin.

        The arithmetic runs in at least float32 (autocast is switched off, so an
        fp16/bf16 latent or an AMP region cannot reintroduce half-precision tail
        rounding) and in float64 when the latent or the parameters are float64.
        The result has that compute dtype.
        """
        dtype = torch.promote_types(
            torch.promote_types(latent.dtype, self.threshold_base.dtype),
            torch.promote_types(self.threshold_deltas.dtype, torch.float32))
        logsigmoid = torch.nn.functional.logsigmoid
        with _full_precision_scope(latent.device):
            latent = latent.to(dtype)
            # Center BEFORE adding gaps: (base + gap) - latent can erase an
            # ordinary gap when base and latent share a large common offset.
            # Using the raw width with that rounded interval would even make
            # the class probabilities sum to more than one.
            steps = torch.nn.functional.softplus(self.threshold_deltas.to(dtype))
            offsets = torch.cat([steps.new_zeros(1), steps.cumsum(0)])
            z = (self.threshold_base.to(dtype) - latent).unsqueeze(1) + offsets
            at_or_below = logsigmoid(z)       # log P(y <= k),  k = 0..K-2
            above = logsigmoid(-z)            # log P(y > k),   k = 0..K-2
            width = logsigmoid(self.threshold_deltas.to(dtype)).unsqueeze(0)
            interior = at_or_below[:, 1:] + above[:, :-1] + width
            return torch.cat([at_or_below[:, :1], interior, above[:, -1:]], dim=1)

    def ordinal_loss(self, representation, classes, mask):
        """Cumulative-logit negative log likelihood over ``ordinal_classes`` bins.

        ``mask`` is a per-row **weight** (a boolean is read as 0/1). Rows with zero weight are
        removed BEFORE the projection: a zero multiplied into a NaN input row still poisons the
        shared weights in backward (``0 * nan``), so ineligible rows must never reach
        ``self.latent``. The loss is the weight-normalised mean over the active rows, and the
        returned count is the number of positive-weight rows. Labels of active rows must be integers
        inside ``[0, ordinal_classes)``: an out-of-range label is an error, not a clamp.
        """
        rows = representation.shape[0]
        weights = _validated_weights(mask, rows)
        active = weights > 0
        # Everything the active rows say is judged BEFORE the shared projection runs.
        labels = _index_vector(classes, rows, name="classes")
        active_labels = _where(labels, active).to(dtype=torch.long)
        require(bool(((active_labels >= 0) & (active_labels < self.ordinal_classes)).all()),
                f"An active ordinal label lies outside [0, {self.ordinal_classes}): "
                f"{active_labels[(active_labels < 0) | (active_labels >= self.ordinal_classes)][:3].tolist()}")
        latent = self.latent(_where(representation, active))
        if not bool(active.any()):
            return differentiable_zero(latent), 0
        require(bool(torch.isfinite(latent).all()),
                "A positive-weight ordinal row produced a nonfinite latent; give it zero weight or fix the input")
        log_probabilities = self.ordinal_log_probabilities(latent)
        picked = log_probabilities.gather(1, active_labels.to(latent.device).unsqueeze(1)).squeeze(1)
        return -_weighted_mean(picked, _where(weights, active)), int(active.sum())

    def interval_loss(self, representation, lower, upper, finite_lower, finite_upper,
                      assay_indices, mask, *, reported=None):
        """Interval-censored Gaussian negative log likelihood.

        ``reported`` is the measurement's own uncertainty -- a reported standard
        error, or the replicate spread where no SE was published -- and it is
        combined with the learned per-assay scale in quadrature:
        ``s^2 = exp(2 log s_assay) + se^2``. Ignoring it makes every replicate of a
        construct with a 0.4-pKD fit uncertainty as informative as one with 0.01,
        and the learned scale then absorbs the average of the two. A row whose
        reported value is absent or non-finite contributes the learned scale alone,
        which is the same code path rather than a second noise model.

        ``mask`` is a **weight** per entry, not a 0/1 flag: ``head_outcome`` passes one
        entry per replicate, weighted ``1 / (replicates in its construct)``. The loss is the
        weight-normalised mean over the eligible entries. The returned count
        is the number of entries with positive weight -- replicates, not constructs. It must
        never be derived from ``mask.sum()``: twelve weights of 1/12 sum to 0.99999988 in
        float32 and ``int()`` of that is 0. A caller that needs a construct count (the
        accumulator's unit) counts distinct constructs itself.
        """
        rows = representation.shape[0]
        mask = _validated_weights(mask, rows, name="replicate weight")
        active = mask > 0
        ids = _index_vector(assay_indices, rows, name="assay_indices")
        lower, upper = _aligned(lower, rows, name="lower"), _aligned(upper, rows, name="upper")
        finite_lower = _flag_vector(finite_lower, rows, name="finite_lower")
        finite_upper = _flag_vector(finite_upper, rows, name="finite_upper")
        active_ids = _where(ids, active).to(device=self.log_scale.device, dtype=torch.long)
        require(bool(((active_ids >= 0) & (active_ids < len(self.assays))).all()),
                f"An active observation names an assay outside the {len(self.assays)} enrolled: "
                f"{active_ids[(active_ids < 0) | (active_ids >= len(self.assays))][:3].tolist()}")
        # Exclude ineligible rows before the projection as well as the likelihood.
        # Backpropagating a zero weight through a NaN input still poisons weight gradients.
        latent = self.latent(_where(representation, active))
        if not bool(active.any()):
            return latent.sum(), 0
        precision = torch.promote_types(torch.float32, torch.promote_types(lower.dtype, upper.dtype))
        if not _supports_float64(self.log_scale.device):
            # The SCALE lives on this device, and MPS cannot hold float64: widening it to match host float64 bounds
            # raised ``Cannot convert a MPS Tensor to float64``. Only the scale is capped. The bounds are left
            # exactly as given, so the CPU fallback in ``interval_log_probability`` still sees their full width
            # (a float64 interval ``[1, 1 + 2**-30]`` collapses to a point if it is narrowed to float32).
            precision = torch.float32
        # Floor in log space BEFORE exponentiating: below log(1e-3) - 87 the float32 exp is exactly
        # zero, and a scale of zero is not a small noise level but an invalid Gaussian.
        log_scale = _floor(self.log_scale.index_select(0, active_ids), LOG_MIN_OBSERVATION_SCALE)
        scale = log_scale.to(torch.promote_types(log_scale.dtype, precision)).exp()
        if reported is not None:
            extra = torch.as_tensor(reported, dtype=scale.dtype, device=scale.device)
            extra = _where(extra.expand_as(mask), active)
            extra = torch.where(torch.isfinite(extra) & (extra > 0), extra,
                                torch.zeros_like(extra))
            scale = torch.hypot(scale, extra)
        log_probability = interval_log_probability(
            latent, scale, _where(lower, active), _where(upper, active),
            finite_lower=_where(finite_lower, active), finite_upper=_where(finite_upper, active))
        return -_weighted_mean(log_probability, _where(mask, active)), int(active.sum())

    def enrichment_loss(self, representation, left_rows, right_rows, mask):
        """Within-study pairwise ordering: ``softplus(-(f(left) - f(right)))``.

        ``left`` is the more-enriched member of each pair. Deliberately a ranking
        loss: an enrichment ratio and a titration KD do not share a scale, and the
        only claim this source supports is an ordering within its own study.

        ``mask`` is a per-pair weight. Only the representation rows that an ACTIVE pair
        references are projected (each once), so an inactive pair, or a row no active pair
        mentions, cannot leak ``0 * nan`` gradients into the shared head. The loss is the
        weight-normalised mean over active pairs; the count is the number of positive-weight pairs.
        """
        # Rank first (a scalar has no ``shape[0]``), then dtype, then alignment: all before any projection.
        left = _index_vector(left_rows, None, name="left_rows")
        right = _index_vector(right_rows, None, name="right_rows")
        require(left.shape == right.shape,
                f"left_rows and right_rows must be aligned one-dimensional vectors, got "
                f"{tuple(left.shape)} and {tuple(right.shape)}")
        weights = _validated_weights(mask, left.shape[0], name="pair weight")
        active = weights > 0
        if not bool(active.any()):
            return differentiable_zero(self.latent(representation[:0])), 0
        left = _where(left, active).to(device=representation.device, dtype=torch.long)
        right = _where(right, active).to(device=representation.device, dtype=torch.long)
        bad = (left < 0) | (left >= representation.shape[0]) | (right < 0) | (right >= representation.shape[0])
        require(not bool(bad.any()),
                f"An active pair references a row outside [0, {representation.shape[0]}): "
                f"{torch.cat([left[bad], right[bad]])[:3].tolist()}")
        referenced = torch.unique(torch.cat([left, right]))          # sorted, each row once
        latent = self.latent(representation[referenced])
        require(bool(torch.isfinite(latent).all()),
                "A row referenced by a positive-weight pair produced a nonfinite latent; give the pair "
                "zero weight or fix the input")
        # The margin is formed in at least float32, and with autocast off: an fp16 latent of +-40000 is
        # fine, but the difference of two of them is not, and ``softplus`` of an infinite margin is not a
        # loss. The subtraction and the softplus share one full-precision scope.
        with _full_precision_scope(latent.device):
            wide = latent.to(torch.promote_types(latent.dtype, torch.float32))
            margin = wide[torch.searchsorted(referenced, left)] - wide[torch.searchsorted(referenced, right)]
            per_pair = torch.nn.functional.softplus(-margin)
        return _weighted_mean(per_pair, _where(weights, active)), int(active.sum())

    FORMAT = "observation-heads/1"

    def checkpoint_state(self):
        """``(state, meta)``. ``meta`` names the assay each ``log_scale`` entry belongs to.

        ``log_scale`` is indexed by assay *position*, so two heads with the same number of assays
        and different names have identically shaped tables whose entries mean different things.
        """
        return ({key: value.detach().clone() for key, value in self.state_dict().items()},
                {"format": self.FORMAT, "assays": list(self.assays),
                 "ordinal_classes": self.ordinal_classes})

    def load_checkpoint_state(self, state, meta):
        """Restore :meth:`checkpoint_state`, refusing any mismatch BEFORE a tensor is copied.

        The assay order must match exactly: a head built from the same names in another order has
        a different ``log_scale`` indexing, and silently permuting a learned noise scale between
        studies is the failure this guards. Nothing here reorders by name.
        """
        require(isinstance(meta, dict) and meta.get("format") == self.FORMAT,
                f"observation-head checkpoint format {None if not isinstance(meta, dict) else meta.get('format')!r} "
                f"is not {self.FORMAT!r}")
        missing = [name for name in ("assays", "ordinal_classes") if name not in meta]
        require(not missing,
                f"The observation-head checkpoint's metadata is missing {missing}; without the assay "
                "order its per-assay noise scales cannot be matched to this head's studies")
        require(isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()),
                "The observation-head checkpoint state is not a flat mapping of tensors")
        # A string is iterable: ``list("ab") == ["a", "b"]`` would pass a head built from the assays
        # "a" and "b" a checkpoint whose assay field is the TEXT "ab". The field must be a sequence.
        require(isinstance(meta["assays"], (list, tuple)) and all(isinstance(a, str) for a in meta["assays"])
                and list(meta["assays"]) == list(self.assays),
                f"The checkpoint's assays {meta.get('assays')!r} are not this head's {list(self.assays)}; "
                "the per-assay noise scale would be applied to the wrong studies")
        require(meta.get("ordinal_classes") == self.ordinal_classes,
                f"The checkpoint has {meta.get('ordinal_classes')} ordinal classes, this head "
                f"{self.ordinal_classes}")
        expected = self.state_dict()
        require(isinstance(state, dict) and set(state) == set(expected),
                f"The checkpoint's keys differ from the head's: missing "
                f"{sorted(set(expected) - set(state))[:6]}, unexpected {sorted(set(state) - set(expected))[:6]}")
        for key, value in expected.items():
            require(tuple(state[key].shape) == tuple(value.shape),
                    f"{key} has shape {tuple(state[key].shape)}, the head holds {tuple(value.shape)}")
            # ``load_state_dict`` casts into the receiver without a word; a wider tensor would be
            # rounded. Same dtype, or one that loses nothing, is the only thing that loads.
            require(state[key].dtype == value.dtype
                    or (state[key].dtype.is_floating_point and value.dtype.is_floating_point
                        and torch.finfo(state[key].dtype).eps >= torch.finfo(value.dtype).eps
                        and torch.finfo(state[key].dtype).max <= torch.finfo(value.dtype).max
                        and torch.finfo(state[key].dtype).tiny >= torch.finfo(value.dtype).tiny),
                    f"{key} is {state[key].dtype} and the head holds {value.dtype}; loading would "
                    "silently round it")
        self.load_state_dict(state, strict=True)
        return {"format": self.FORMAT, "keys": len(state)}

    def document(self):
        return {"assays": list(self.assays), "ordinal_classes": self.ordinal_classes,
                "kinds": list(KINDS),
                "threshold_parameterisation": "theta_0 free, theta_k = theta_{k-1} + softplus(d_k)",
                "scale_parameterisation": "one learned log sigma per enrolled assay",
                "shared": ("one projection and one scalar for every kind. A per-assay predictor "
                           "would let each source fit its own function and make transfer "
                           "untestable."),
                "min_observation_scale": MIN_OBSERVATION_SCALE}


def _is_count(value):
    """A nonnegative integer that is not a bool: ``True`` would otherwise count as one row."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class HeadAccumulator:
    """Per-kind loss and eligible-row accumulation, for train and eval alike.

    The eligible-row counter is the load-bearing part. ``add-model-head``'s two
    silent failures are (a) accumulating in train but not in eval, so the reported
    metric is always the initial value, and (b) a filter that matches nothing, so
    the reported metric is always zero. Both look like results.

    The totals are checkpoint state. A resumed run that started this accumulator at zero would
    report the head diagnostics of the post-resume segment under the name of the whole run, so
    :meth:`state` / :meth:`load` carry the sums through a checkpoint. A checkpoint written before
    that existed carries no head state; :meth:`begin_after` starts counting from the resume step
    and records the uncounted prefix, so the report says it covers the later updates only and
    keeps saying so through every later save and resume.
    """

    STATE_VERSION = 1
    STATE_KEYS = frozenset({"version", "kinds", "loss", "rows", "batches", "uncounted_updates"})

    def __init__(self, kinds=KINDS):
        self.kinds = tuple(kinds)
        self.reset()

    def reset(self):
        self.loss = {kind: 0.0 for kind in self.kinds}
        self.rows = {kind: 0 for kind in self.kinds}
        self.batches = {kind: 0 for kind in self.kinds}
        self.uncounted_updates = 0
        return self

    def state(self):
        """The raw sums (``loss * rows``) in fresh dicts, so a later ``add`` cannot edit a copy."""
        return {"version": self.STATE_VERSION, "kinds": list(self.kinds),
                "loss": {kind: float(self.loss[kind]) for kind in self.kinds},
                "rows": {kind: int(self.rows[kind]) for kind in self.kinds},
                "batches": {kind: int(self.batches[kind]) for kind in self.kinds},
                "uncounted_updates": int(self.uncounted_updates)}

    def load(self, state, *, step):
        """Restore :meth:`state` output at update ``step``, or refuse and leave this untouched.

        ``None`` is refused like any other malformed value: a checkpoint that carries the key
        with nothing in it is damaged, not a legacy checkpoint (which lacks the key; see
        :meth:`begin_after`). A summed loss may be negative, because a Gaussian log density can
        exceed one, so only finiteness is required of it.
        """
        require(_is_count(step), f"head accumulator: the resume step {step!r} is not a count")
        require(isinstance(state, dict),
                f"head accumulator: state is a {type(state).__name__}, not a dict")
        require(set(state) == self.STATE_KEYS,
                f"head accumulator: state keys {sorted(map(str, state))} are not "
                f"{sorted(self.STATE_KEYS)}")
        version = state["version"]
        require(_is_count(version) and version == self.STATE_VERSION,
                f"head accumulator: state version {version!r} is not {self.STATE_VERSION}")
        kinds = state["kinds"]
        require(isinstance(kinds, (list, tuple)) and tuple(kinds) == self.kinds,
                f"head accumulator: state kinds {kinds!r} are not {list(self.kinds)}")
        for name in ("loss", "rows", "batches"):
            require(isinstance(state[name], dict) and set(state[name]) == set(self.kinds),
                    f"head accumulator: {name!r} is not a mapping over exactly {list(self.kinds)}")
        for kind in self.kinds:
            loss, rows, batches = state["loss"][kind], state["rows"][kind], state["batches"][kind]
            require(isinstance(loss, float) and math.isfinite(loss),
                    f"head accumulator: the {kind!r} loss sum {loss!r} is not a finite float")
            require(_is_count(rows) and _is_count(batches),
                    f"head accumulator: the {kind!r} counts rows={rows!r} batches={batches!r} are "
                    "not nonnegative integers")
            require(rows == 0 or batches > 0,
                    f"head accumulator: {kind!r} has {rows} rows in zero batches")
            require(rows > 0 or loss == 0.0,
                    f"head accumulator: {kind!r} has a loss sum of {loss!r} over zero rows")
        uncounted = state["uncounted_updates"]
        require(_is_count(uncounted) and uncounted <= step,
                f"head accumulator: uncounted_updates {uncounted!r} is outside [0, {step}]")
        self.loss = {kind: float(state["loss"][kind]) for kind in self.kinds}
        self.rows = {kind: int(state["rows"][kind]) for kind in self.kinds}
        self.batches = {kind: int(state["batches"][kind]) for kind in self.kinds}
        self.uncounted_updates = int(uncounted)
        return self

    def begin_after(self, step):
        """The legacy path: no recorded totals, so count from ``step`` and remember the gap."""
        require(_is_count(step), f"head accumulator: the resume step {step!r} is not a count")
        self.reset()
        self.uncounted_updates = int(step)
        return self

    def add(self, kind, loss, rows):
        require(kind in self.kinds, f"Unknown head kind {kind!r}")
        self.loss[kind] += float(loss) * int(rows)
        self.rows[kind] += int(rows)
        self.batches[kind] += 1
        return self

    def mean(self, kind):
        return None if self.rows[kind] == 0 else self.loss[kind] / self.rows[kind]

    def require_nonempty(self, kinds, *, label="observation heads"):
        empty = sorted(kind for kind in kinds if self.rows.get(kind, 0) == 0)
        require(not empty,
                f"{label}: the head kind(s) {empty} saw zero eligible rows, so their reported "
                "metric is not a measurement. Either the eligibility filter matches nothing or "
                "the accumulator is not being updated on this code path; both produce a "
                "plausible-looking number.")
        return True

    def document(self):
        complete = self.uncounted_updates == 0
        coverage = ("all updates" if complete else
                    f"updates after {self.uncounted_updates} only; legacy checkpoint carried no "
                    "head state")
        return {"mean_loss": {kind: self.mean(kind) for kind in self.kinds},
                "eligible_rows": dict(self.rows), "batches": dict(self.batches),
                "complete": complete, "uncounted_updates": int(self.uncounted_updates),
                "coverage": coverage,
                "rule": "a kind with zero eligible rows reports null, never 0.0"}
