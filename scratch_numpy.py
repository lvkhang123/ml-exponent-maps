
"""
Day 3 - NumPy essentials
Created on Fri Aug  7 2026
@author: Owner

Five NumPy operations needed to reproduce Fig. 1 of
Baro & Vives, Phys. Rev. E 85, 066121 (2012).

Each section notes where it will be used later in the project.
"""

import numpy as np

# A seeded generator makes every run reproducible: same seed, same numbers.
# Reproducibility is a requirement of the project (Day 26), so the habit
# starts here. Avoid the older np.random.seed() style.
rng = np.random.default_rng(42)


# =============================================================================
# 1. LOG SPACING  ->  builds both axes of the exponent map
# =============================================================================
# logspace(0, 8, 9) gives 9 points from 10^0 to 10^8.
# The EXPONENTS are evenly spaced; the VALUES are not - the gap from
# 1 to 10 is 9, but from 1e7 to 1e8 it is ninety million.
# This is why Fig. 1 uses logarithmic axes: the data spans 8 decades,
# and on linear axes everything below 1e7 would collapse into one pixel.

edges = np.logspace(0, 8, 9)
print("logspace values: ", edges)
print("their log10:     ", np.log10(edges))   # -> [0 1 2 ... 8], a plain sequence

# Later: X_low and X_high grids are built exactly this way.


# =============================================================================
# 2. BOOLEAN MASKS  ->  the naive way to window data (Day 15)
# =============================================================================
x = rng.random(1000)          # 1000 uniform draws on [0, 1)
print("\nfirst five x:    ", x[:5])

# A comparison does NOT return a count - it returns a True/False array
# of the same length, answering the question element by element.
mask = x > 0.7
print("first five mask: ", mask[:5])
print("mask dtype:      ", mask.dtype)        # bool

# np.sum counts the Trues, because True == 1 and False == 0.
# Expect ~300: uniform data means ~30% of draws land above 0.7.
print("count above 0.7: ", np.sum(mask))

# A mask can also SELECT the matching elements.
selected = x[mask]
print("selected count:  ", len(selected))
print("selected range:  ", selected.min(), selected.max())   # nothing below 0.7

# Two conditions combined. Note '&' not 'and' - Python's 'and' fails on
# arrays. The parentheses are mandatory: '&' binds tighter than '>'.
window = x[(x > 0.2) & (x < 0.8)]
print("count in 0.2-0.8:", len(window))       # ~600, since the band covers 60%

# Later: every pixel of the map is "keep data between X_low and X_high,
# then fit". This line is that operation in miniature.


# =============================================================================
# 3. LOGS  ->  the data side of the ML estimator, Eq. (4)
# =============================================================================
# np.log is the NATURAL log (base e). np.log10 is base 10.
# The paper uses natural log throughout.
print("\nlog(e) =         ", np.log(np.exp(1)))    # 1.0, as it must be

mean_log = np.log(x).mean()
print("mean of log x:   ", mean_log)
# Negative, because every value is below 1. For uniform data on (0,1)
# the true value is exactly -1.

# Watch the estimate converge as the sample grows. Error shrinks like
# 1/sqrt(n): 100x more data buys 10x more precision.
print("\nconvergence of mean(log x):")
for n in [100, 10_000, 1_000_000]:
    print(f"  n = {n:>9}  ->  {np.log(rng.random(n)).mean():.6f}")

# This is the same effect Fig. 1 is about: its four panels differ only in N,
# and the plateau is only clean once N is around 1e4 or more.
#
# IMPORTANT: (1/n) * sum(ln Xi) is the entire left-hand side of Eq. (4).
# One line of code. Week 2 builds the model side to match it.


# =============================================================================
# 4. SEARCHSORTED  ->  find window boundaries without scanning (Day 16)
# =============================================================================
xs = np.sort(x)               # sort ONCE; reused for every window afterwards
print("\nfirst five sorted:", xs[:5])

# searchsorted answers: "where would this value slot in to keep the
# array sorted?" Because everything before that index is smaller, it also
# tells you HOW MANY elements lie below - without inspecting any of them.
# It binary-searches: ~10 steps on 1000 elements instead of 1000.
idx = np.searchsorted(xs, 0.5)
print("index for 0.5:   ", idx)
print("value below it:  ", xs[idx - 1])       # just under 0.5
print("value at it:     ", xs[idx])           # just over 0.5

# The form actually used later. 'left' and 'right' control which side
# exact matches fall on, which fixes whether endpoints are included.
lo, hi = 0.2, 0.8
i = np.searchsorted(xs, lo, side='left')
j = np.searchsorted(xs, hi, side='right')
print("count in window: ", j - i)             # same answer as the mask above

# Same result, very different cost: the mask touches all 1000 elements,
# this touches about 20.


# =============================================================================
# 5. CUMSUM  ->  window sums in one subtraction (Day 16)
# =============================================================================
small = np.array([1, 2, 3, 4, 5])
csum = np.cumsum(small)
print("\narray:           ", small)
print("cumulative sum:  ", csum)

# Sum of elements 2..4 (the values 3, 4, 5) = 15 - 3 = 12,
# read straight off the cumsum without touching the original array.
print("sum of last three:", csum[4] - csum[1])

#   GENERAL RULE:  sum(i..j) = cumsum[j] - cumsum[i-1]
#
# One subtraction, whatever the window width.
#
# Prepending a zero removes the special case at i = 0, so the formula
# works uniformly. Week 3 will use this form on the logs of the data.
csum0 = np.concatenate([[0.0], np.cumsum(small)])
print("padded cumsum:   ", csum0)
print("sum of last three:", csum0[5] - csum0[2])   # same 12, no edge case


# =============================================================================
# THE SYNTHESIS
# =============================================================================
# Sections 4 and 5 combine into the Week 3 optimisation:
#
#   sort the data once, cumsum the logs once
#   -> searchsorted gives the index range for any window   (~20 operations)
#   -> cumsum gives sum(ln Xi) over it                     (1 subtraction)
#
# Cost per pixel drops from O(N) to O(log N). A 60x60 map over 1e6 points
# runs in well under a second instead of minutes.