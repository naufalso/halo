# 01 Competitions

Competition scope for this project.

## White Circle Halo (main target)

Post-train a model with Halo so it gets measurably better at something useful. The submitted model must be trained with Halo `whitehalo==1.3.0`, built from Halo's `competition` branch.

Deliverables:

- the model on the Hugging Face Hub;
- the full training data and the code that generated it, including which models generated it;
- the Halo config, seed and exact command;
- our eval with code, data, a generator and one command that scores a model;
- the writeup on a Hugging Face Space or Lovable, open without sign-in;
- an X post linking to the writeup;
- coding-agent trajectories with secrets removed.

Everything is public by the final submission. Code, data pipelines, datasets and evals are Apache 2.0.

How judges check entries:

- rerun our eval on base and ours over 3 seeds;
- make fresh items with our generator;
- check training data for overlap with the eval and fresh items;
- run a short general-skills check (a large drop disqualifies);
- read 100 random training rows;
- retrain the top 5 per track from our recipe and seed.

Everything except retraining and evaluating must run within 30 minutes on the public Halo image.

Scoring: objective result 35, usefulness 20, data and evals 20, writeup 25. They state that a clean writeup with no AI slop matters. Teams have at most 4 people (GitHub collaborators on the private repo). Prompt injection aimed at reviewers disqualifies.
