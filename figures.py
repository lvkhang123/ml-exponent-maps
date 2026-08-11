
"""
Created on Mon Aug 10 20:51:08 2026
@author: Owner
 
Day 6 - Checkpoint A: verify the sampler's shape.
 
Day 5 confirmed the sampler's endpoints. This checks the shape in between:
histogram 1e6 draws with logarithmic bins and confirm the density follows
x^-1.55 over eight decades.
 
NOTE: this verifies the SAMPLER, not a measurement technique. The reference
line uses a slope we already know. Extracting an unknown exponent from data
is a different problem - see Day 12.
"""
 
import numpy as np
import matplotlib.pyplot as plt
from sampler import sample
import os
 
# Parameters matching Fig. 1 of Baro & Vives 2012.
GAMMA, XMIN, XMAX = 1.55, 1.0, 1e8
 
# Seeded generator: same seed, same numbers, every run.
rng = np.random.default_rng(42)
x = sample(1_000_000, GAMMA, XMIN, XMAX, rng)
print(len(x), x.min(), x.max())
 
# THE TRAP: linear bins on power-law data dump nearly every point into the
# first bin and leave the tail empty, producing an apparent curve that is
# pure binning artefact. logspace gives bins of constant RATIO, not constant
# width, which is what this data needs.
bins = np.logspace(0, 8, 50)
counts, edges = np.histogram(x, bins=bins, density=True)
 
# Geometric mean of each bin's edges, not the arithmetic mean. On log axes
# the geometric mean is the visual centre; the arithmetic mean would shift
# every point rightward and bias the apparent slope.
centres = np.sqrt(edges[:-1] * edges[1:])
 
# Each count is ~0.56x the one before. Bins step by a factor of
# 10^(8/49) = 1.456 in x, so for a density ~ x^-1.55 the drop per bin
# should be 1.456^-1.55 = 0.558. The exponent is already confirmed here,
# before anything is plotted.
print(counts[:5])
 
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(centres, counts, 'o', ms=4, label='sampled data')
 
# reference line of slope -1.55, anchored to the first data point
ref = counts[0] * (centres / centres[0]) ** (-GAMMA)
ax.plot(centres, ref, '-', lw=1, label=r'slope $-1.55$')
 
# Log-log axes are essential: the data spans 8 decades in x and 12 in
# density. On linear axes everything would collapse into the origin.
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('$x$')
ax.set_ylabel('probability density $g(x)$')
ax.legend()
fig.tight_layout()
 
# exist_ok=True means this does nothing if the folder already exists,
# rather than raising an error on the second run.
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/checkpoint_A_sampler.png', dpi=300)
 
# READING THE RESULT
# Straight over eight decades - Checkpoint A passes. Two deviations, both
# expected:
#
# 1. Scatter above x ~ 1e6: those bins hold a handful of counts out of a
#    million, so Poisson noise dominates. Same effect that produces the
#    ragged contour lines near the diagonal of Fig. 1.
#
# 2. The final point drops below the line: the last bin ends at 1e8 but the
#    sample maximum is ~9.9e7, so the bin is only partly populated and reads
#    low. A truncation artefact - the same one that makes the region right
#    of X_max in the exponent maps unreliable.
 
