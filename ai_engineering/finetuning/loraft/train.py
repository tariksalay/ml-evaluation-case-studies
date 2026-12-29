import argparse
import json
import os
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from .data import completion_for, generate, prompt_for
from .metrics import score


def chat_prompt(tokenizer, text):
    """The model's own chat format when it has one, so the base model is not handicapped."""
    content = prompt_for(text)
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
    return content + "\nJSON:"


def encode(rows, tokenizer, max_length=256):
    encoded = []
    for row in rows:
        prompt = tokenizer(chat_prompt(tokenizer, row["text"]), add_special_tokens=False)["input_ids"]
        answer = tokenizer(completion_for(row["label"]), add_special_tokens=False)["input_ids"]
        ids = (prompt + answer + [tokenizer.eos_token_id])[-max_length:]
        keep = len(answer) + 1
        # The loss counts only the answer: prompt positions are masked.
        encoded.append({"input_ids": ids, "labels": [-100] * (len(ids) - keep) + ids[-keep:]})
    return encoded


def collate(batch, pad_id):
    width = max(len(x["input_ids"]) for x in batch)

    def pad(key, value):
        return torch.tensor([x[key] + [value] * (width - len(x[key])) for x in batch])

    ids = pad("input_ids", pad_id)
    mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"])) for x in batch])
    return {"input_ids": ids, "labels": pad("labels", -100), "attention_mask": mask}


@torch.no_grad()
def generate_answers(model, tokenizer, rows, device):
    model.eval()
    outputs = []
    for row in rows:
        inputs = tokenizer(chat_prompt(tokenizer, row["text"]), return_tensors="pt",
                           add_special_tokens=False).to(device)
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        outputs.append(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return outputs


def load_base(name, four_bit, device):
    if four_bit:
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(name, quantization_config=config,
                                                    device_map={"": device})
    return AutoModelForCausalLM.from_pretrained(name).to(device)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="outputs")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train-size", type=int, default=1500)
    p.add_argument("--eval-size", type=int, default=300)
    args = p.parse_args(argv)

    set_seed(13)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    four_bit = device == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    test = generate("test", args.eval_size)

    # Base and merged are both benchmarked in full precision, so only the adapter differs.
    base = load_base(args.model, False, device)
    base_outputs = generate_answers(base, tokenizer, test, device)
    del base
    model = load_base(args.model, four_bit, device)
    if four_bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    import wandb

    mode = os.getenv("WANDB_MODE") or ("online" if os.getenv("WANDB_API_KEY") else "offline")
    run = wandb.init(project="lora-ticket-triage", mode=mode, dir=str(out), config=vars(args))

    def loader(rows, shuffle):
        return DataLoader(encode(rows, tokenizer), batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=lambda b: collate(b, tokenizer.pad_token_id))

    train_loader = loader(generate("train", args.train_size), True)
    val_loader = loader(generate("val", args.eval_size), False)
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=args.lr)
    history, steps = [], []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
            steps.append(round(loss.item(), 4))
        model.eval()
        with torch.no_grad():
            val = sum(model(**{k: v.to(device) for k, v in b.items()}).loss.item() for b in val_loader)
        row = {"epoch": epoch + 1, "train_loss": total / len(train_loader), "val_loss": val / len(val_loader)}
        history.append(row)
        run.log(row)
        print(json.dumps(row))

    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "merged")
    del model
    # Merge into full precision weights; merging into 4 bit weights would lose accuracy.
    merged = PeftModel.from_pretrained(load_base(args.model, False, device), out / "adapter").merge_and_unload()
    merged.save_pretrained(out / "merged")
    merged_outputs = generate_answers(merged, tokenizer, test, device)
    result = {
        "base": score(base_outputs, test), "merged": score(merged_outputs, test), "history": history,
        "step_loss": steps,
        "setup": {**vars(args), "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                  "four_bit": four_bit},
        "predictions": [{"text": row["text"], "label": row["label"], "base": b, "merged": m}
                        for row, b, m in zip(test, base_outputs, merged_outputs)],
    }
    run.summary.update({f"test_{k}": v for k, v in result["merged"].items()})
    run.finish()
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("base", "merged")}, indent=2))
    return result


if __name__ == "__main__":
    main()
