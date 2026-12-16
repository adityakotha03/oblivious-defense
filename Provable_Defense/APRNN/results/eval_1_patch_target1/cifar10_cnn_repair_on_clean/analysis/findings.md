- **Baseline:** clean accuracy 78.34%, ASR 33.81%.

- **Highest observed clean accuracy:** n=1, k=7, B=3; clean accuracy **78.34%**, ASR **33.81%**, delta L2 **0.000**. The clean-accuracy change is +0.00 pp.

- **Lowest observed ASR:** n=500, k=9, B=3; ASR **19.13%**, clean accuracy **77.38%**, delta L2 **13.930**. The clean drawdown is 0.96 pp.

- **Matched layer comparison, n=1, B=3:** switching k=7 → k=9 changes clean accuracy by +0.00 pp and ASR by +0.00 pp; delta L2 changes from 0.000 to 0.000.

- **Matched layer comparison, n=50, B=3:** switching k=7 → k=9 changes clean accuracy by -0.30 pp and ASR by -12.18 pp; delta L2 changes from 6.219 to 6.166.

- **Matched bound comparison, n=10, k=9:** increasing B=3 → 6 changes clean accuracy by +3.39 pp and ASR by +4.99 pp; delta L2 changes from 5.468 to 7.051.

- **Interpretation:** assess clean accuracy, ASR, and triggered accuracy together. Satisfying the repair points and reducing ASR do not by themselves establish a useful repair.
