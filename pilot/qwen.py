"""Optional frozen model backend. No imports needed for offline tests."""
def load():
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from audit import claim

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check your PyTorch installation.")
    name = "Qwen/Qwen2.5-VL-3B-Instruct"
    processor = AutoProcessor.from_pretrained(name)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    answers = [processor.tokenizer.encode(a, add_special_tokens=False)
               for a in ("yes", "no", "uncertain")]

    @torch.inference_mode()
    def score(scene, color):
        image = Image.new("RGB", (336, 336), "white")
        draw = ImageDraw.Draw(image)
        for i, rgb in enumerate(scene):
            x, y = 168*(i%2)+14, 168*(i//2)+14
            draw.rectangle((x, y, x+139, y+139), fill=rgb)
        prompt = "Does the image support this claim? " + claim(color) + (
            " Answer yes if supported, no if contradicted, uncertain if unclear.")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        scores = []
        for ids in answers:
            target = inputs.input_ids.new_tensor([ids])
            seq = torch.cat((inputs.input_ids, target), dim=1)
            batch = dict(inputs, input_ids=seq, attention_mask=torch.ones_like(seq))
            logits = model(**batch, use_cache=False).logits[:, -len(ids)-1:-1].float()
            scores.append(logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).mean().item())
        return scores
    return score
