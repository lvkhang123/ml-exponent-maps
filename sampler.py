
"""
Day 5 - Power-law sampler
Created on Sun Aug  9 2026
@author: Owner
 
Inverse-transform sampling for a doubly-bounded power law.
This is the data source for all four panels of Fig. 1 in
Baro & Vives, Phys. Rev. E 85, 066121 (2012).
 
Derived from Eq. (12) by integrating to get the CDF, setting F(x) = z,
and inverting. The result is equivalent to the paper's Eq. (13) under
the substitution z -> 1 - z: theirs maps z = 0 to xmax, this one maps
z = 0 to xmin. Both draw from the identical distribution.
"""
 
import numpy as np
 
 
# =============================================================================
# THE SAMPLER
# =============================================================================
 
def sample(n, gamma, xmin, xmax, rng):
    """
    Draw n values from a power law with exponent gamma on [xmin, xmax].
 
    Parameters
    ----------
    n : int
        Number of values to draw.
    gamma : float
        Power-law exponent. Must be > 1.
    xmin, xmax : float
        Lower and upper bounds of the distribution.
    rng : numpy.random.Generator
        Seeded generator, e.g. np.random.default_rng(42).
 
    Returns
    -------
    ndarray of shape (n,)
    """
    a = 1.0 - gamma          # appears four times below; compute once
    z = rng.random(n)        # all n uniform draws at once - no loop needed
 
    # x = [ xmin^a - z*(xmin^a - xmax^a) ]^(1/a)
    #
    # Two precedence traps live in this line:
    #   - the exponent MUST be written **(1/a). Writing **1/a means
    #     (bracket**1)/a, which runs fine and gives wrong numbers.
    #   - keeping the bracket unexpanded avoids a sign error. Expanding
    #     -z*(xmin^a - xmax^a) gives -z*xmin^a PLUS z*xmax^a, and that
    #     plus sign is easy to lose.
    return (xmin**a - z * (xmin**a - xmax**a)) ** (1.0 / a)
 
 
# =============================================================================
# VERIFICATION
# =============================================================================
# Everything below runs ONLY when this file is executed directly (F5 in
# Spyder). It is skipped when another file does `from sampler import sample`.
#
# Without this guard, importing the sampler would re-run the 20-repeat loop
# below every time - which matters in Week 3, where this module gets imported
# constantly.
 
if __name__ == "__main__":
 
    # Parameters matching Fig. 1 of the paper.
    GAMMA, XMIN, XMAX = 1.55, 1.0, 1e8
 
    rng = np.random.default_rng(42)
 
    # --- Check 1: does the output land inside the stated bounds? -------------
    # Necessary but weak - a broken formula could still pass this.
    x = sample(100_000, GAMMA, XMIN, XMAX, rng)
    print("Check 1  range:", x.min(), "to", x.max())
 
    # --- Check 2: does the sample maximum grow with N? ----------------------
    # It should, but single runs are erratic: the maximum of a heavy-tailed
    # sample is itself highly variable, so one lucky draw at n=1000 can beat
    # a thousand unlucky ones at n=10000.
    print("\nCheck 2  single-run maxima (expect noise):")
    for n in [1_000, 10_000, 100_000, 1_000_000]:
        print(f"  n = {n:>9}  ->  {sample(n, GAMMA, XMIN, XMAX, rng).max():.3e}")
 
    # --- Check 3: median over repeats, and comparison with theory -----------
    # Taking the median of many runs removes the noise and exposes the trend.
    #
    # Theory: P(X > x) ~ x^-(gamma-1) = x^-0.55, so the largest of N draws
    # sits roughly where that probability falls to 1/N:
    #       x_max_expected ~ 10^(log10(N) / 0.55)
    # This prediction uses only the exponent - the code is never told it.
    print("\nCheck 3  median of 20 runs vs theory:")
    for n in [1_000, 10_000, 100_000]:
        maxes = [sample(n, GAMMA, XMIN, XMAX, rng).max() for _ in range(20)]
        predicted = 10 ** (np.log10(n) / (GAMMA - 1.0))
        print(f"  n = {n:>7}   measured {np.median(maxes):.3e}   "
              f"predicted {predicted:.3e}")
 
    # The first two rows agree within ~50%. The third is off by a factor of
    # 15, and that disagreement is real: the prediction assumes an UNBOUNDED
    # power law. At n=1e5 it wants 1.2e9, past the 1e8 ceiling, so the sample
    # piles up just below 1e8 instead.
    #
    # So the truncation is not gradual - it is negligible, then suddenly
    # dominant, somewhere between n=1e4 and n=1e5. Worth noting in the
    # Day 28 write-up.
 
