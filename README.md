# ml-exponent-maps

Reproducing the maximum-likelihood (ML) exponent maps from Baró & Vives (2012), a method for estimating power-law exponents when the data has both a lower and an upper cutoff.

**Status:** in progress. The power-law sampler is written and checked; the exponent maps come next.

![Sampled data following a power law with slope -1.55](figures/checkpoint_A_sampler.png)

*One million samples follow the expected x^(-1.55) line over eight decades.*

## Files

- `sampler.py`: draws samples from a power law bounded on both sides, using inverse-transform sampling
- `figures.py`: checks the sampler against the known slope and saves the figure above
- `scratch_numpy.py`: short NumPy exercises for the operations the project needs

## Running it

```bash
pip install numpy matplotlib
python sampler.py
python figures.py
```

## Reference

J. Baró and E. Vives, "Analysis of power-law exponents by maximum-likelihood maps," *Phys. Rev. E* **85**, 066121 (2012). [doi:10.1103/PhysRevE.85.066121](https://doi.org/10.1103/PhysRevE.85.066121). Free preprint: [arXiv:1202.2043](https://arxiv.org/abs/1202.2043).
