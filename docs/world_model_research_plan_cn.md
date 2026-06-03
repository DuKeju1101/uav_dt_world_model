# 世界模型增强数字孪生无人机安全通信控制研究计划

## 课题定位

本分支将原有数字孪生无人机安全通信控制平台扩展为 world-model-enhanced digital twin。旧课题的核心是数字孪生状态老化、同步预算有限和移动窃听者条件下的风险感知联合控制；新课题的核心改为学习 UAV-Eve-twin-channel 动态，并用 learned world model 预测候选动作的未来安全通信风险。

## World Model 的角色

World model 在本项目中承担三个角色：

1. 学习状态-动作到未来安全通信结果的动态映射，包括 `true_r_sec`、`outage`、`realized_loss`、`eve_error` 和 `cert_slack`。
2. 作为数字孪生 residual corrector，补偿 Kalman twin、AoI、sigma 和经验风险估计器无法完整刻画的动态偏差。
3. 为后续 `wm_rollout_joint` 提供 imagined rollout，使控制器能够在执行前评估同步、轨迹、源功率和干扰功率的长期影响。

## 当前第一阶段实现

第一阶段先实现轻量 NumPy world model baseline，不引入深度学习依赖：

- `models/world_model.py`：基于 ridge ensemble 的多任务 world model。
- `experiments/collect_world_model_data.py`：从现有仿真器和 baseline 策略采集 observation-action-transition 数据。
- `experiments/train_world_model.py`：训练 world model 并输出训练误差和不确定性。
- `experiments/evaluate_world_model.py`：在 holdout 数据上评估预测误差。

## 后续方法扩展

后续建议按以下顺序推进：

1. 将 ridge ensemble 替换或扩展为 latent recurrent world model。
2. 增加 `policies/wm_rollout_joint.py`，用 learned model 进行 imagined rollout。
3. 增加 conformal calibration，将 world model 的 secrecy-loss 预测转化为风险上界。
4. 构造 unseen stress scenarios，评估跨 Eve 速度、同步失败率、LoS/NLoS 参数和同步预算的泛化能力。

## 论文主张

新论文不应写成“对 rollout_joint 的小改进”，而应强调：

- learning-based future dynamics for UAV digital twins；
- imagined rollout for secure communication control；
- uncertainty-aware secrecy-loss prediction；
- limited-synchronization risk-aware planning；
- cross-scenario generalization under adaptive eavesdroppers。
