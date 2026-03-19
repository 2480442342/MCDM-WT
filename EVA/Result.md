
# EVA Result for generated_result(VAE Model)
        Final unique ID to use: generated_result
        Synthetic Data Shape: (510, 21)
        Real Data Shape: (511, 21)
        Training MLP Discriminator for 20 epochs...
        Discriminator Accuracy: 0.5005
        Discriminative Score: 0.0005 (Lower is better)
        ------------------------------
        Evaluating Statistical Metrics...
        1. Average Wasserstein Distance: 3.0976 (Lower is better)
        Top 3 features with largest Wasserstein Distance:
        - GeneratorSpeedMean: 16.3981
        - GridPhaseCurrentBCMean: 10.8403
        - GridPhaseCurrentABMean: 10.5008
        e:\CMPASS\AMyProject\EVA\eva_TSTR.py:104: DeprecationWarning: The `disp` argument is deprecated and will be removed in SciPy 1.18.0.
        covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
        2. Fréchet Distance (FD): 306.1860 (Lower is better)
        ------------------------------
        ========================================
        Summary of Evaluation Metrics:
        1. Discriminative Score: 0.0005 (Ideal: 0.0)
        2. Avg Wasserstein Dist: 3.0976 (Ideal: 0.0)
        3. Fréchet Distance  : 306.1860 (Ideal: 0.0)
        ========================================
        Calculating t-SNE...

