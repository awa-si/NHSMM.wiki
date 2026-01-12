<html>
<body>
<!--StartFragment--><html><head></head><body><h1>Neural Hidden Semi-Markov Model (NHSMM)</h1><p>Welcome to the <strong>NHSMM</strong> project.</p><p>This repository provides a <strong>modular, extensible implementation of Neural Hidden Semi-Markov Models</strong>, combining classical HSMM structure with neural parameterization and context-conditioned components, implemented in PyTorch.</p><hr><h2>Overview</h2><p>A <strong>Hidden Semi-Markov Model (HSMM)</strong> extends the standard Hidden Markov Model (HMM) by explicitly modeling <strong>state durations</strong>, rather than relying on geometric self-transitions.</p><p>A <strong>Neural HSMM (NHSMM)</strong> further generalizes this framework by:</p><ul><li><p>Parameterizing distributions with neural networks</p></li><li><p>Allowing <strong>context-dependent</strong> initial states, durations, transitions, and emissions</p></li><li><p>Supporting both <strong>discrete and continuous</strong> emission models</p></li><li><p>Enabling fully differentiable, end-to-end training</p></li></ul><hr><h2>Model Factorization</h2><p>The joint distribution factorizes as:</p><pre><code>p(z₁) · ∏ₜ p(dₜ | zₜ) · p(zₜ₊₁ | zₜ, dₜ) · ∏ₜ p(xₜ | zₜ)
</code></pre><p>Where:</p><ul><li><p><strong>zₜ</strong> — latent state</p></li><li><p><strong>dₜ</strong> — state duration</p></li><li><p><strong>xₜ</strong> — observation</p></li></ul><hr><h2>Core Components</h2>
Component | Description
-- | --
Initial | Initial state distribution p(z₁)
Duration | Duration distribution `p(dₜ
Transition | State transitions `p(zₜ₊₁
Emission | Observation model `p(xₜ
Neural | Shared neural base class

<p>Typical tensors:</p><ul><li><p>Initial: <code inline="">[K]</code></p></li><li><p>Duration: <code inline="">[K, D]</code></p></li><li><p>Transition: <code inline="">[K, K]</code> or <code inline="">[K, D, K]</code></p></li><li><p>Emission: <code inline="">[K, F]</code></p></li></ul><hr><h2>Training</h2><p>The NHSMM is designed for:</p><ul><li><p>EM-style training</p></li><li><p>Gradient-based optimization</p></li><li><p>Variational or exact inference (implementation-dependent)</p></li></ul><p>All parameters are standard <code inline="">torch.nn.Parameter</code> objects and can be optimized using any PyTorch optimizer.</p><hr><h2>Intended Use Cases</h2><ul><li><p>Speech and audio segmentation</p></li><li><p>Activity recognition</p></li><li><p>Temporal pattern discovery</p></li><li><p>Sequence modeling with explicit durations</p></li><li><p>Weakly supervised temporal alignment</p></li></ul><hr><h2>Repository Structure</h2><pre><code>nhsmm/
├── distributions/
│   ├── categorical.py
│   ├── student_t.py
├── models/
│   ├── neural.py
│   ├── initial.py
│   ├── duration.py
│   ├── transition.py
│   └── emission.py
├── inference/
├── training/
└── utils/
</code></pre><hr><h2>References</h2><ul><li><p>Rabiner, L. R. (1989). <em>A Tutorial on Hidden Markov Models</em></p></li><li><p>Yu, S. (2010). <em>Hidden Semi‑Markov Models</em></p></li><li><p>Johnson et al. (2016). <em>Bayesian Nonparametric HSMMs</em></p></li><li><p>Kingma &amp; Welling (2014). <em>Auto‑Encoding Variational Bayes</em></p></li></ul><hr><h2>License</h2><p>Specify the license here (e.g. MIT, Apache 2.0).</p><hr><h2>Contributions</h2><p>Contributions are welcome.</p><p>Please open issues or pull requests for:</p><ul><li><p>Bug reports</p></li><li><p>Feature requests</p></li><li><p>Performance improvements</p></li><li><p>Additional inference backends</p></li></ul></body></html><!--EndFragment-->
</body>
</html>