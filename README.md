# ddql

This repository is the official code release of our NeurIPS 2026 paper ***[Deep Double Q-learning](https://arxiv.org/abs/2507.00275)***. This project was done in collaboration with Martha White and Marlos C. Machado. Deep Double Q-learning (DDQL) adapts the Double Q-learning algorithm to Deep RL.


### Installation
To install the package and the dependencies needed for training, run
```
pip install -e .
```
To also install the dependencies for the plotting scripts and the tests, run
```
pip install -e ".[plot,test]"
```
You can also install just one of these extras, e.g. `pip install -e ".[plot]"`.

## Reproducing Results

To reproduce our results, run
```
python scripts/train_dqn_atari_sticky.py --agent <agent> --env <env>
```
The main agents are `double_dqn_tuned`, `double_head_ddql_tuned`, `mlp_ddql_tuned`, and `double_net_ddql_tuned`. A longer list of agents is in [`ddql/common.py`](ddql/common.py). For example, 
```
python scripts/train_dqn_atari_sticky.py --agent double_dqn_tuned --env ALE/Breakout-v5
```

The correct settings for the various results in the paper are:
- DDQL: `python scripts/train_dqn_atari_sticky.py --agent double_head_ddql_tuned --env ALE/Breakout-v5`
- DM-DDQL: `python scripts/train_dqn_atari_sticky.py --agent mlp_ddql_tuned --env ALE/Breakout-v5`
- DN-DDQL: `python scripts/train_dqn_atari_sticky.py --agent double_net_ddql_tuned --env ALE/Breakout-v5`
- Double DQN (tuned): `python scripts/train_dqn_atari_sticky.py --agent double_dqn_tuned --env ALE/Breakout-v5`

If you do not have a GPU, run the commands above with the additional flag `--gpu -1`.

### Citations

If you use DDQL or this repository, please cite the following:

```
@inproceedings{ddql,
 author = {Nagarajan, Prabhat and White, Martha and Machado, Marlos C.},
 booktitle = {Neural Information Processing Systems},
 title = {{Deep Double Q-learning}},
 year = {2026}
}
```

If you use this repository for your research, please additionally cite
```
@article{JMLR:v22:20-376,
  author  = {Yasuhiro Fujita and Prabhat Nagarajan and Toshiki Kataoka and Takahiro Ishikawa},
  title   = {ChainerRL: A Deep Reinforcement Learning Library},
  journal = {Journal of Machine Learning Research},
  year    = {2021},
  volume  = {22},
  number  = {77},
  pages   = {1-14},
  url     = {http://jmlr.org/papers/v22/20-376.html}
}
```
This is the PFRL library on which this repository is based.

## Third-Party Code

[`plotting/iqm.py`](plotting/iqm.py) is derived from
[google-research/rliable](https://github.com/google-research/rliable)
(Copyright 2021 The Rliable Authors), which is licensed under the Apache
License, Version 2.0. A copy of that license is included at
[`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt), and the modifications made
to the original code are described in the header of `plotting/iqm.py`. That file
remains under the Apache License 2.0; the rest of this repository is MIT
licensed.

If you use the interquartile mean / stratified bootstrap plots produced by this
repository, please also cite the rliable paper:
```
@article{agarwal2021deep,
  title={Deep Reinforcement Learning at the Edge of the Statistical Precipice},
  author={Agarwal, Rishabh and Schwarzer, Max and Castro, Pablo Samuel
          and Courville, Aaron and Bellemare, Marc G},
  journal={Advances in Neural Information Processing Systems},
  year={2021}
}
```
