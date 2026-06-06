# GRPO Dataset Report

- trajectory_path: `workspace/training/trajectories.jsonl`
- output_dir: `workspace/training/grpo`
- total_trajectories: 21
- eligible_trajectories: 21
- group_count: 3
- prompt_group_count: 3
- preference_pair_count: 4
- min_group_size: 2
- min_reward: 0.0
- average_group_size: 3.667
- average_reward: 0.911

## Skipped
- skipped_no_reward: 0
- skipped_low_reward: 0
- skipped_small_group: 10

## Tool Counts
- a2a: 1
- anp: 1
- calculator: 1
- mcp: 4
- memory: 1
- paper_rag: 9
- terminal: 1

## Outputs
- groups: `workspace\training\grpo\grpo_groups.jsonl`
- prompts: `workspace\training\grpo\grpo_prompts.jsonl`
- preference_pairs: `workspace\training\grpo\preference_pairs.jsonl`
- report: `workspace\training\grpo\grpo_report.md`