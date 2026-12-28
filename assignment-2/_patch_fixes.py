"""Apply the audited bug fixes to `CS781_Assignment2 copy.ipynb`.

Each entry is an exact source substring inside one code cell plus its replacement.
Every patch is asserted to match exactly once, so the script fails loudly if the
notebook ever drifts from the version this script was written against.

Fixes
-----
1. cell 262 `evaluate_model_bleu`  -- `pred_ids, _ = model.greedy_decode(...)` crashed
   (`ValueError: not enough values to unpack`) whenever a *native* model was passed
   with `is_attention=True`: the scratch attention wrapper returns `(ids, weights)`
   but `NativeSeq2Seq`/`NativeSeq2SeqAttn` return either a bare tensor or a
   2-tuple.  The return value is now normalised instead of being unpacked blindly.
2. cell 262 comparison suite       -- the bare `except` printed "[Evaluation Error]"
   and hid the traceback; it now prints the exception type and message.
3. cell 272 a2 parity table        -- `uses_attn = "attention" in variant` is True for
   the string "RNN no-attention", which mis-routed the no-attention native models to
   the attention decoder.  The flag now comes from the model itself.
4. cell 272 a2 parity table        -- the native BLEU scores are published under the
   `bleu_native_*` names that the final results table (Q5) reads, which previously
   showed a misleading 0.00.
5. cell 292 submission archive     -- the zip was named "CS781-A2-[RollNo].zip"; it
   now uses the actual roll number (230040).
6. cell 296 local verification     -- `NativeSeq2SeqAttn` was constructed with an
   `is_lstm=` keyword it does not accept, so the two native attention checkpoints
   reported an ERROR instead of a BLEU score.
"""
import json

PATH = "CS781_Assignment2 copy.ipynb"

PATCHES = [
    # ---------------------------------------------------------------- fix 1
    (262,
     """            # Generate predictions based on architecture capability
            if is_attention and hasattr(model, "greedy_decode"):
                pred_ids, _ = model.greedy_decode(single_src)
            else:
                pred_ids = greedy_decode(model, single_src)
""",
     """            # Generate predictions using the model's own decoder when it has one, and
            # the shared free decoder otherwise.  The scratch attention wrapper
            # (`Seq2SeqAttn`) returns (token_ids, attention_weights) while the native
            # wrappers return only token_ids, so the result is normalised here instead
            # of being unpacked blindly.  (`is_attention` is kept for backwards
            # compatibility but is no longer needed to route the call.)
            if hasattr(model, "greedy_decode"):
                decoded = model.greedy_decode(single_src)
                pred_ids = decoded[0] if isinstance(decoded, tuple) else decoded
            else:
                pred_ids = greedy_decode(model, single_src)
"""),
    # ---------------------------------------------------------------- fix 2
    (262,
     """        except Exception as e:
            print(f"{model_name:<35} | {impl_type:<15} | [Evaluation Error]")
""",
     """        except Exception as e:
            # Surface the real cause instead of silently masking a broken evaluation.
            print(f"{model_name:<35} | {impl_type:<15} | [Evaluation Error] "
                  f"{type(e).__name__}: {e}")
"""),
    # ---------------------------------------------------------------- fix 3
    (272,
     """    n_params = count_parameters(model)
    if known_bleu is None:
        uses_attn = "attention" in variant or "Bahdanau" in variant
        known_bleu = evaluate_model_bleu(model, test_loader, is_attention=uses_attn)
""",
     """    n_params = count_parameters(model)
    if known_bleu is None:
        # NOTE: the substring test `"attention" in variant` is wrong here -- the display
        # string "RNN no-attention" also contains "attention".  The capability is read
        # off the model object instead.
        uses_attn = hasattr(model, "greedy_decode")
        known_bleu = evaluate_model_bleu(model, test_loader, is_attention=uses_attn)
"""),
    # ---------------------------------------------------------------- fix 4
    (272,
     """    a2_rows.append((variant, impl, model, n_params, known_bleu))
    print(f"{variant:<34}{impl:<18}{n_params:>13,}{known_bleu:>12.2f}")
print("-" * 96)
""",
     """    a2_rows.append((variant, impl, model, n_params, known_bleu))
    print(f"{variant:<34}{impl:<18}{n_params:>13,}{known_bleu:>12.2f}")
print("-" * 96)

# Publish the freshly measured native BLEU scores under the names that the final
# results table (Q5) reads, so that table does not fall back to a placeholder 0.00.
bleu_native_noattn = next(b for v, impl, _, _, b in a2_rows
                          if v == "GRU no-attention" and impl.startswith("PyTorch"))
bleu_native_dot = next(b for v, impl, _, _, b in a2_rows
                       if v == "GRU + dot attention" and impl.startswith("PyTorch"))
bleu_native_bah = next(b for v, impl, _, _, b in a2_rows
                       if v == "GRU + Bahdanau" and impl.startswith("PyTorch"))
print(f"\\nNative test BLEU recorded for the results table: "
      f"no-attn {bleu_native_noattn:.2f} | dot {bleu_native_dot:.2f} | Bahdanau {bleu_native_bah:.2f}")
"""),
    # ---------------------------------------------------------------- fix 5
    (292,
     'SUBMISSION_BASENAME = "CS781-A2-[RollNo]"',
     'SUBMISSION_BASENAME = "CS781-A2-230040"   # roll number (the archive must be CS781-A2-[RollNo].zip)'),
    # ---------------------------------------------------------------- fix 6
    (296,
     """        model = wrap_cls(encoder, decoder, num_layers=2, is_lstm=is_lstm) if wrap_cls_name != "Seq2SeqAttn" \\
            else wrap_cls(encoder, decoder, num_layers=2)
""",
     """        # `NativeSeq2SeqAttn` does not accept an `is_lstm` argument, so the wrapper is
        # built per class instead of through a single conditional expression.
        if wrap_cls_name in ("Seq2SeqAttn", "NativeSeq2SeqAttn"):
            model = wrap_cls(encoder, decoder, num_layers=2)
        else:
            model = wrap_cls(encoder, decoder, num_layers=2, is_lstm=is_lstm)
"""),
]

nb = json.load(open(PATH, encoding="utf-8"))
applied = 0
for idx, old, new in PATCHES:
    src = "".join(nb["cells"][idx]["source"])
    hits = src.count(old)
    if hits != 1:
        raise SystemExit(f"cell {idx}: expected exactly 1 match, found {hits} for:\n{old!r}")
    nb["cells"][idx]["source"] = src.replace(old, new).splitlines(keepends=True)
    applied += 1

json.dump(nb, open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"applied {applied} patches to {PATH}")

# every code cell must still parse
import ast
import re as _re

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    if not code.strip():
        continue
    probe = "\n".join(_re.sub(r"^\s*[!%].*$", "pass", ln) for ln in code.split("\n"))
    try:
        ast.parse(probe)
    except SyntaxError as exc:
        raise SystemExit(f"SYNTAX ERROR in cell {i}: {exc}")
print("all code cells parse OK")
