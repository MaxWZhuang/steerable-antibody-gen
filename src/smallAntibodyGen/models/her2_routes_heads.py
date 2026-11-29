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
    return contextlib.nullcontext()


def interval_log_probability(mu, scale, lower, upper, *, finite_lower, finite_upper):
    """``log P(lower <= Y <= upper)`` for ``Y ~ Normal(mu, scale)``, stably.

    Four cases, all in one function so a source cannot get a different noise model
    merely by being uncensored:

    * both bounds finite and distinct -- ``log(Phi(b) - Phi(a))``;
    * ``upper`` infinite -- right-censored, ``log_ndtr(-a)``;
    * ``lower`` infinite -- left-censored, ``log_ndtr(b)``;
    * bounds equal -- a point observation, the Gaussian log density.

    Open, point and interval rows are evaluated separately so an undefined
    derivative in a discarded branch cannot contaminate a point or tail.
    """
    dtype = torch.float32
    for tensor in (mu, scale, lower, upper):
        dtype = torch.promote_types(dtype, tensor.dtype)
    with _full_precision_scope(mu.device):
        # Subtracting two log-CDFs in the same extreme tail can discard a
        # representable interval width even with a stable expm1 implementation.
        work_dtype = dtype if mu.device.type == "mps" else torch.float64
        mu, scale, lower, upper, finite_lower, finite_upper = torch.broadcast_tensors(
            mu.to(work_dtype), scale.to(work_dtype), lower.to(work_dtype), upper.to(work_dtype),
            finite_lower, finite_upper)
        require(torch.isfinite(mu).all() and torch.isfinite(scale).all() and (scale > 0).all(),
                "A Gaussian needs finite means and positive finite scales")
        require(torch.isfinite(lower[finite_lower]).all() and torch.isfinite(upper[finite_upper]).all(),
                "A bound marked finite must have a finite value")
        scale = scale.clamp_min(MIN_OBSERVATION_SCALE)
        both = finite_lower & finite_upper
        require((lower[both] <= upper[both]).all(), "Inverted observation interval")
        out = mu * 0.0 + scale * 0.0
        right = finite_lower & ~finite_upper
        left = finite_upper & ~finite_lower
        out[right] = _log_ndtr((mu[right] - lower[right]) / scale[right])
        out[left] = _log_ndtr((upper[left] - mu[left]) / scale[left])
        point = both & (lower == upper)
        z = (lower[point] - mu[point]) / scale[point]
        log_normalizer = 0.5 * math.log(2.0 * math.pi)
        out[point] = -0.5 * z.square() - scale[point].log() - log_normalizer

        interval = both & (lower < upper)
        a = (lower[interval] - mu[interval]) / scale[interval]
        b = (upper[interval] - mu[interval]) / scale[interval]
        width = (upper[interval] - lower[interval]) / scale[interval]
        mid = a + 0.5 * width
        # In this regime integration by midpoint has relative error < 1e-9.
        # Computing width before centering preserves sub-ULP differences in z.
        narrow = width * (1.0 + mid.abs()) < 1e-4
        log_mass = torch.empty_like(a)
        log_mass[narrow] = width[narrow].log() - 0.5 * mid[narrow].square() - log_normalizer
        a, b = a[~narrow], b[~narrow]
        small = _log_ndtr(torch.where(a >= 0, -b, a))
        big = _log_ndtr(torch.where(a >= 0, -a, b))
        log_mass[~narrow] = big + torch.log(-torch.expm1(small - big))
        out[interval] = log_mass
        return out.to(dtype)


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
        return torch.exp(self.log_scale.index_select(0, assay_indices))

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
        """Cumulative-logit negative log likelihood over ``ordinal_classes`` bins."""
        latent = self.latent(representation)
        if mask.sum() == 0:
            return differentiable_zero(latent), 0
        log_probabilities = self.ordinal_log_probabilities(latent)
        picked = log_probabilities.gather(1, classes.unsqueeze(1).clamp(
            0, self.ordinal_classes - 1)).squeeze(1)
        weights = mask.to(picked.dtype)
        per_row = -picked * weights
        return per_row.sum() / torch.clamp(weights.sum(), min=1.0), int(mask.sum())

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
        require(torch.isfinite(mask).all() and (mask >= 0).all(), "Invalid replicate weight")
        active = mask > 0
        # Exclude ineligible rows before the projection as well as the likelihood.
        # Backpropagating a zero weight through a NaN input still poisons weight gradients.
        latent = self.latent(representation[active])
        if not bool(active.any()):
            return latent.sum(), 0
        precision = torch.promote_types(torch.float32, torch.promote_types(lower.dtype, upper.dtype))
        log_scale = self.log_scale.index_select(0, assay_indices[active])
        scale = log_scale.to(torch.promote_types(log_scale.dtype, precision)).exp()
        if reported is not None:
            extra = torch.as_tensor(reported, dtype=scale.dtype, device=scale.device)
            extra = extra.expand_as(mask)[active]
            extra = torch.where(torch.isfinite(extra) & (extra > 0), extra,
                                torch.zeros_like(extra))
            scale = torch.hypot(scale, extra)
        log_probability = interval_log_probability(
            latent, scale, lower[active], upper[active],
            finite_lower=finite_lower[active], finite_upper=finite_upper[active])
        weights = mask[active].to(log_probability.dtype)
        return -(log_probability * weights).sum() / weights.sum(), int(active.sum())

    def enrichment_loss(self, representation, left_rows, right_rows, mask):
        """Within-study pairwise ordering: ``softplus(-(f(left) - f(right)))``.

        ``left`` is the more-enriched member of each pair. Deliberately a ranking
        loss: an enrichment ratio and a titration KD do not share a scale, and the
        only claim this source supports is an ordering within its own study.
        """
        latent = self.latent(representation)
        if mask.sum() == 0:
            return differentiable_zero(latent), 0
        margin = latent.index_select(0, left_rows) - latent.index_select(0, right_rows)
        per_pair = torch.nn.functional.softplus(-margin) * mask
        return per_pair.sum() / torch.clamp(mask.sum(), min=1.0), int(mask.sum())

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
