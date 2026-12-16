# TMS 基线 FDC 与 zALFF 的三项配对分析

本包只使用新版 C3 的 ABS_pooled_fixed9 空间风险图。旧版 156 区的原稿风险权重不进入任何检验。使用同一位患者的 FDC 脑区向量和 zALFF 脑区向量，三项分析都不在 TMS 上重新训练 PCA。研究问题与上轮将单一 PC1 标量和 zALFF 差值做相关不同。

## 1　服务器运行

将完整 ZIP 上传至服务器。示例解压位置在 TMS_FDC_NT 目录。

```bash
cd /data02/linzhenzong/GB2/Pan-neuro/TMS_FDC_NT/
unzip TMS_fixed9_crossmodal.zip
cd TMS_fixed9_crossmodal
python -m pip install -r requirements.txt
python run_crossmodal.py
```

已有可用的 NumPy、pandas、SciPy、openpyxl 时可以跳过安装。建议 Python 3.10 或更高版本。仅重新生成 NIfTI 或从公开原图复核时需要 nibabel。主程序不联网。默认输出到当前目录下的 `TMS_fixed9_crossmodal_results`。再次运行使用新目录，如 `python run_crossmodal.py --out-dir results_02`。可用 `python selftest.py` 在临时目录做合成数据测试。

| 默认输入 | 用途 |
|---|---|
| `/data02/linzhenzong/GB2/Pan-neuro/TMS_FDC_NT/4S156/FDC_signed_mean_QC_4S156.csv` | subject_id 及 ROI_001 到 ROI_156。按 C3 ABS 流程对有符号分区均值取绝对值，即 abs(mean(T)) |
| `/data02/linzhenzong/GB2/Pan-neuro/TMS_ses01_ALFF/4S156/` | 优先读取 alff_4s156_long.tsv，否则查找所有 roi_local_metrics.tsv。使用 zALFF、脑区编号、名称、有效体素数和覆盖率 |
| `/data02/linzhenzong/GB2/Pan-neuro/TMS_FDC_NT/TMS_INFO.xlsx` | 第一张表，ID、mRS、mRS_3m 和可选组别。按项目约定把 mRS 视为基线分数 |

可用 `--root` 改 Pan-neuro 根目录，或分别指定 `--signed-roi`、`--alff-input`、`--clinical-file`。仅做全部影像分析可用 `--no-clinical`。更多选项用 `python run_crossmodal.py --help`。

## 2　先检查样本

- 仅使用 ses01。数字 1、TMS001、sub-TMS001ses01 均按 TMS001 处理，请确认数字确实是同一编号体系。重复 FDC 行、临床 ID 或扫描内脑区会报错。
- 若明确识别到 PAT 与 HC 等标签，会筛选患者。数字分组编码没有自动推断。请核对 group_qc.csv，按数据字典选择实际患者组。示例为 `python run_crossmodal.py --group-column 组别 --include-group PAT --out-dir results_PAT`。多个患者组可重复指定。未指定筛选且未识别到明确健康对照时，全体包括所有合格影像配对，允许临床缺行。
- mRS 只接受 0–6 的整数，未随访及非法值均无有效分数，非法值标记为 invalid。列名存在歧义时可指定 `--id-column ID --mrs-column mRS --mrs3-column mRS_3m`。不同列名应传入实际字段名。
- all_paired 为全部配对，mrs_available 为基线 mRS 有效者，mrs_only_no_3m 为基线有效而 3 月无有效分数者，mrs_3m_available 为 3 月有效者。分组有重叠。少于 4 人保留人数及 insufficient_pairs，不提供组统计量。分析不把 mRS 作为因变量。
- 每次扫描取新版模板、FDC、zALFF 共同有限且有效体素数大于 0、覆盖率合法的脑区。默认至少 125 区，每侧风险方向至少 10 区。允许通过 `--min-coverage 0.8` 做预先确定的额外质控。合格重复扫描在受试者内先取有效脑区交集，逐次空间标准化后等权平均，再在共同区重新标准化。每位患者只贡献一对脑图。

## 3　查看 analysis_summary.csv

每组各三行。首先看 all_paired。estimate 为效应量，ci95_low 和 ci95_high 为其置信区间，p_primary 为该行双侧 P，p_holm_all_3 为全体三项 P 的 Holm 校正结果。其余分组、秩相关和配对特异性分析均作探索性结果，未包含在此三项校正中。每个方法均保留实际 n 和 status。

### A1_contrast　同一风险图、同一权重、同一差值方向

设脑区风险权重为 t。对每个模态的脑区向量做患者内空间标准化，得到 u，使用样本标准差。计算

```text
D = sum(t*u | t>0) / sum(t | t>0) - sum((-t)*u | t<0) / sum(-t | t<0)
```

患者之间检验 Corr(D_FDC, D_zALFF)。estimate 是 Pearson r，95% CI 用 Fisher 变换。另给 Spearman ρ 和交换患者标签的双侧置换 P。正相关表示较偏向风险图正区的 FDC 患者，其 zALFF 也相对偏向正区。

### A2_risk_similarity　两种影像与风险图的连续空间相似度

先算每人的 S_FDC = Pearson(FDC, t) 和 S_zALFF = Pearson(zALFF, t)，再跨患者相关两个 S。检验与 A1 相同。内层只取相似度 r，不对每个脑区当独立观察值做普通显著性推断。

**A1 和 A2 在完整 152 区上必然等价。** 风险图在这 152 区的均值为 0、样本标准差为 1，正、负权重的绝对值之和相等。因此对任一模态都有 D = 151 × S / sum(t | t>0) ≈ 2.30625018 × S。如果所有患者都使用完整 152 区，两种患者间相关相同。个人掩膜不完整时，t 在保留脑区的均值可能偏离 0，此时结果可能不同。两项不能当作两次独立验证。程序逐人校验该关系，输出 contrast_vs_similarity_check.csv。

### A3_within_spatial　同一患者的 FDC 和 zALFF 脑图是否空间一致

首先，在每人自己的共同有效脑区内直接计算 Pearson(FDC, zALFF)。该分析仅用新版图确定可用脑区，不对两种脑图再次乘风险权重。正值表示同一患者中 FDC 幅度偏大的区域往往有较高 zALFF。负值表示相反。

然后，在每组所有患者共同有效的脑区上重算个体 r。默认组内公共脑区至少 100 个，少于此数记录 too_few_common_rois，保留个体结果，不补零。n_common_rois 为实际公共区数。组效应 estimate = tanh(mean(atanh(r_i)))，每位患者等权。95% CI 用患者为单位重采样。descriptive_r_individual_masks 是个人掩膜下的描述性组平均，和公共区估计可有差异。

**空间检验**固定 FDC，使用 [Wagner 与 Dray 的 Moran 谱随机化方法](https://doi.org/10.1111/2041-210X.12407) 的 singleton 方案随机化 zALFF。按左皮层、右皮层、皮层下及小脑分块，以 1 mm MNI 图谱脑区质心间欧氏距离倒数作为块内权重。各块均值和 Moran 分量的功率保持不变。群体每次对所有人的 zALFF 图使用同一套谱符号翻转，保留患者间空间协方差。默认 9,999 次。零分布可因固定分块均值而偏离 0，故 p_primary 取加一校正的双侧等尾概率。该检验以所选质心距离模型为条件，无法完整描述皮层折叠和表面测地距离。患者 bootstrap 区间和空间零检验回答不同问题。

**配对特异性检验**额外将完整 zALFF 图在患者之间置换，保持每张图的空间结构。若 paired_minus_unpaired_z 为正且 p_identity_perm 较小，提示本人配对的平均空间相关高于跨人配对。若空间检验显著而配对检验未见证据，不能据此断定存在个体特异性。该置换假定组内患者标签可交换，未按病灶侧别、站点等额外分层。空间相关本身不证明因果关系。

## 4　配套文件

| 文件 | 内容 |
|---|---|
| patient_scores.csv | 每人一行。两种差值、两种地图相似度、within_r、within_p_spatial 以及全体患者内空间检验的 BH 校正 within_q_bh |
| patient_roi_pairs.csv | 进入分析的每对 ROI 和模态值，支持逐人复核 |
| run_qc.csv、group_qc.csv | 扫描质控及工作簿分组人数 |
| group_common_rois.csv、group_common_scores.csv | A3 各组共同脑区及组内每人重算的相关 |
| risk_map_used.csv、analysis_config.json | 运行中的模板与参数、分组、软件版本 |
| fixed9_risk_and_geometry.csv、C3_fixed9_risk_4S156.nii.gz | 冻结模板及其 MNI152NLin6Asym 1 mm NIfTI。保留 156 个 ROI 编号，缺失区和图外背景为空 |

患者级结果请留在受控环境中。项目未将任何患者记录打包。

### 按历史名单与临床资料可用性复算 A3

在服务器上用新版脚本读取上一次输出的 `patient_scores.csv` 和 `patient_roi_pairs.csv`，同时从同目录的 `analysis_config.json` 读取随机种子、置换次数及组内最少公共脑区数。原结果若缺少配置文件，将沿用原程序默认值。先确认这两个 CSV 来自同一次分析。若尚未生成脑区配对文件，执行一次 `run_crossmodal.py`。

```bash
python rerun_a3_subgroups.py --results-dir /实际路径/TMS_fixed9_crossmodal_results
```

输出包括全体、基线 mRS 可用、3 月 mRS 可用、两个时点均可用、仅基线 mRS 可用。mRS 在这里用来划定人群。若要复算历史 50 人，在同一个命令中提供原始入组表和真正与当前 TMS 数据对应的 ID 列。例如名单用 CSV 保存且字段名是 `ID` 时，运行下列命令。

```bash
python rerun_a3_subgroups.py \
  --results-dir /实际路径/TMS_fixed9_crossmodal_results \
  --historical-ids /实际路径/original_50_ids.csv --id-column ID \
  --out-dir A3_original50_results
```

也支持 Excel、TSV 和每行一个 ID 的 TXT。若采用 `sub001` 等历史脱敏号，请先用正式对照表转换为 `TMS001` 格式。纯数字仅适用于现行临床表已确认的 TMS 编号。程序使用原名单与当前合格影像配对的交集，记录缺失和实际人数。小于 4 人时仅报告人数、掩膜大小及描述性汇总。

先看 `a3_subgroup_summary.csv`，其中含公共脑区数、Fisher 汇总的空间 r、患者 bootstrap 区间、空间置换和患者身份置换 P 值。名单匹配保存在 `historical_roster_match.csv`。其余文件保留掩膜及配置。临床子集和历史名单用于敏感性分析，各子集之间可以重叠。

## 5　156 与 152 的来源

C3 的 run_20261213_154153 归档提供 full_pca/frozen9_formula.csv 及相同九个 PET 输入。先取九列共同有效区，分别标准化，再对 oriented_pc1_weight 加权求和并按 C3 风险方向取反，最后做空间标准化。主程序每次从冻结数据重建、检查文件哈希及所附风险图，确认 51 正、101 负。

旧版脚本 run_fdnt_build_fixed_pc1_map.py 的 parcellate_image 对有限值取均值，保留零。另一路 PET 分区数据排除零值。对照 [Hansen 官方 PET 原图](https://github.com/netneurolab/hansen_receptors/tree/main/data/PET_nifti_images) 和 [AtlasPack 脑区标签](https://github.com/PennLINC/AtlasPack/blob/main/tpl-fsLR_atlas-4S156Parcels_dseg.json)，5-HT2A、5-HT4、5-HTT 三图在 113 左乳头体核、114 左丘脑底核、127 右乳头体核、128 右丘脑底核分别有 83、210、124、196 个体素，三图在每一区均为全零。取有限非零值时四区均无可求均值的体素，冻结表中标为缺失。其余 152 区均值复现误差最大 7.11×10⁻¹⁵。不能据此认定这些核团没有受体。

核查证据见 pet_voxel_audit.csv。若有三张公开原始 NIfTI 及 1 mm 图谱，可运行以下可选步骤。原始 PET 体积未打包，临床主程序无需这些大文件。

```bash
python audit_pet.py --pet-dir /path/to/PET_nifti_images --atlas /path/to/tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz --out audit_repeat.csv
python reference.py /path/to/tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz
```
