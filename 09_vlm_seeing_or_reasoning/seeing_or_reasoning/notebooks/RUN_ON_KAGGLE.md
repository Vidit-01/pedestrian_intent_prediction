# Running the Stage C and D3 notebooks interactively on Kaggle

Both notebooks contain the D14 fix: the output layer gets its own fp32 copy of its weights.

| Notebook | What it does | Inputs to attach | Time once running | Result file |
|---|---|---|---|---|
| `sor_C_qwen.ipynb` | Stage C: R2 oracle cue text + cue-flip, 5,736 text-only passes | `pid-vlm-sor-jobs` (dataset) | ~15–30 min | `sor_results_C_qwen.zip` |
| `sor_D3_qwen.ipynb` | Stage D3: perception, 4,780 video passes (full / person / scene) | `pid-vlm-sor-jobs` (dataset), `pid-vlm-pilot-data` (notebook output), `pid-vlm-sor-crops` (notebook output) | ~2.5–3 h | `sor_results_D3_qwen.zip` |

Run Stage C first: it is short and its report comes next.

## 0. Cancel the queued batch runs

The two queued batch runs hold the account's GPU slots, so cancel them first.

1. On kaggle.com, open **View Active Events**, bottom-left, in the sidebar.
2. Cancel `pid-vlm-sor-c-qwen` and `pid-vlm-sor-d3-qwen`.

If you skip this, an interactive session may be refused, or the same run may happen twice.

## 1. Import the notebook

1. Go to kaggle.com → **Create** → **New Notebook**.
2. Choose **File** → **Import Notebook**, and upload `sor_C_qwen.ipynb` (or `sor_D3_qwen.ipynb`).

## 2. Settings (right-hand panel → Session options)

- **Accelerator:** **GPU T4 x2**. Two GPUs halve the time; the code uses every GPU it finds.
- **Internet:** **On**. It downloads Qwen2.5-VL-3B and installs `transformers==4.51.3`.
- **Persistence:** leave as is.

## 3. Attach the inputs (right-hand panel → **Add Input**)

Search **Your Work** for each input:

- `pid-vlm-sor-jobs`: a **Dataset**. Use the latest version (version 2 or later contains `jobs_D3.jsonl`).
- D3 only:
  - `pid-vlm-pilot-data`: a **Notebook** output, which holds `frames.tar` and `samples_val_S1.jsonl`.
  - `pid-vlm-sor-crops`: a **Notebook** output, which holds `crops.tar` (215 MB).

The code finds the files anywhere under `/kaggle/input/`, so folder names don't matter.

## 4. Run

1. Click **Run All**. Do not edit the config cell.
2. Watch the log for these lines:
   - `C_qwen: 5736 jobs ...` (Stage C) or `D3_qwen: 4780 jobs ...` (D3).
   - `[gpu0] ... jobs` and `[gpu1] ... jobs`. Both GPUs should be working.
   - An example prompt followed by `logits dtype torch.float32`. This line confirms the fp32 output layer; if it says `float16`, stop and tell me.
   - Progress every 200 passes. Neither run should show the error `mat1 and mat2 must have the same dtype`.
   - At the end: `determinism max |ds| = ...`, `worker exit codes [0, 0]`, and the results zip being written.
3. Keep the browser tab open and the computer awake until it finishes. A session that is closed or timed out loses `/kaggle/working`.
4. If the session restarts partway through, run all cells again. Passes already written to `scores_shard*.jsonl` in the same session are skipped (`N already done`).

## 5. Download the result

1. Open the right-hand **Output** panel (`/kaggle/working`).
2. Download:
   - `sor_results_C_qwen.zip` (Stage C) or `sor_results_D3_qwen.zip` (D3).
   - `run_log.txt` as well, in case anything looks off.
3. Save them to:
   - `VLM/PID_vlm_audit/pilot/seeing_or_reasoning/outputs/c_qwen/` (Stage C)
   - `VLM/PID_vlm_audit/pilot/seeing_or_reasoning/outputs/d3_qwen/` (D3)

## 6. Tell Claude

Say "C zip is in". Claude then unzips it and runs `src/stageC.py`. That gives:

- the fp32 output-layer check per answer order × speed;
- the determinism check;
- tie counts;
- R2 AUCs;
- gaps;
- cue-flip signs.

Then Claude writes the Stage C report and updates `results.md` §8.

For D3, Claude runs `src/stageD.py perception`. That produces the perception AUCs, R3 and `jobs_D5.jsonl` (R4). Claude then builds one more short notebook, `sor_D5_qwen.ipynb`: about 956 text passes, 10–15 min, run the same way.

## If something fails

- **"... not found under /kaggle/input"**: an input isn't attached (step 3).
- **Kaggle won't start a second GPU session**: run Stage C, download its zip, stop that session, then start D3.
- **Out of GPU quota**: Kaggle shows the remaining hours under your profile → Settings. Stage C needs about 0.5 h and D3 about 3 h.
- **Any other traceback**: download `run_log.txt` and the error text, and give them to Claude.
