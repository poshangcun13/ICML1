"""Encode public image, caption and spoken-caption splits with frozen checkpoints."""
import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from transformers import AutoModel, AutoModelForSpeechSeq2Seq, AutoProcessor


MODELS = ("clip_b32", "clip_b16", "siglip", "mobileclip2")


def member_by_basename(archive, name):
    return next(m for m in archive.namelist() if Path(m).name == name)


def groups(root, dataset):
    """Return sorted photo IDs, RGB bytes, and equally weighted lists of captions."""
    if dataset == "coco":
        folder = root / "COCO2017"
        data = json.loads((folder / "captions_val2017.json").read_text(encoding="utf-8"))
        captions = defaultdict(list)
        for row in sorted(data["annotations"],key=lambda x:x["id"]):
            captions[row["image_id"]].append(row["caption"])
        with ZipFile(folder/"val2017.zip") as src:
            images = sorted(data["images"],key=lambda row:row["id"])
            assert len(images) == 5000 and len(captions) == 5000
            return [(row["file_name"], src.read("val2017/"+row["file_name"]), captions[row["id"]]) for row in images]
    if dataset == "flickr30k":
        import pyarrow.parquet as pq

        folder = root / "Flickr30k"
        with ZipFile(folder/"caption_datasets.zip") as archive:
            data = json.loads(archive.read(member_by_basename(archive,"dataset_flickr30k.json")))
        split = {row["filename"]: [caption["raw"] for caption in row["sentences"]]
                 for row in data["images"] if row["split"]=="test"}
        files = sorted(folder.glob("test-*-of-00009.parquet"))
        assert len(files)==9 and len(split)==1000
        found = {}
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128,columns=["filename","image"]):
                for row in batch.to_pylist():
                    name = row["filename"]
                    if name in split:
                        assert name not in found
                        found[name] = (name,row["image"]["bytes"],split[name])
        assert set(found)==set(split)
        return [found[name] for name in sorted(found)]
    folder = root / "Flickr8k_Audio"
    with ZipFile(folder/"Flickr8k_text.zip") as archive:
        split = sorted(archive.read(member_by_basename(archive,"Flickr_8k.testImages.txt")).decode().split())
    assert len(set(split))==len(split)==1000
    with ZipFile(folder/"Flickr8k_Dataset.zip") as archive:
        photos = {Path(m).name:m for m in archive.namelist() if m.endswith(".jpg")}
        return [(name,archive.read(photos[name]),None) for name in split]


def photo_tensor(raw):
    with Image.open(BytesIO(raw)) as image:
        return image.convert("RGB")


def normalized(x):
    x = np.asarray(x, dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def duck_features(value):
    if not isinstance(value,torch.Tensor):
        value=value.pooler_output
    return torch.nn.functional.normalize(value.float()).cpu().numpy()


def wave_array(data):
    rate, audio = wavfile.read(BytesIO(data))
    if np.issubdtype(audio.dtype,np.integer):
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float32)/max(info.max,-info.min)
    else:
        audio = audio.astype(np.float32)
    if audio.ndim==2:
        audio=audio.mean(axis=-1)
    if rate!=16000:
        common=gcd(rate,16000)
        audio=resample_poly(audio,16000//common,rate//common)
    return audio


def audio_queries(root, photo_ids):
    sources = root/"Flickr8k_Audio"
    path = sources/"flickr_audio.tar.gz"
    with path.open("rb") as fin:
        digest = hashlib.file_digest(fin, "md5").hexdigest()
    if digest != "9d078f1f150c26e864aa64d1d733779a":
        raise ValueError(f"MIT archive MD5 mismatch: {digest}")
    found = defaultdict(dict)
    stems = {Path(name).stem:name for name in photo_ids}
    with tarfile.open(path,mode="r|gz") as archive:
        mapping=None
        for member in archive:
            if not member.isfile():
                continue
            name=Path(member.name).name
            if name.lower()=="wav2capt.txt":
                with archive.extractfile(member) as f:
                    mapping=f.read().decode("utf-8",errors="replace")
            match=re.fullmatch(r"(.+)_([0-4])\.wav",name,re.IGNORECASE)
            if match and match[1] in stems:
                key, index = stems[match[1]],int(match[2])
                assert index not in found[key]
                with archive.extractfile(member) as f:
                    found[key][index] = f.read()
    assert set(found)==set(photo_ids), f"audio photo coverage {len(found)}/{len(photo_ids)}"
    assert all(set(m)==set(range(5)) for m in found.values())
    assert mapping, "Official wav2capt.txt is missing"
    by_wave={Path(fields[0]).name: fields[1] for line in mapping.splitlines()
             if len(fields:=line.split())>=2 and fields[0].lower().endswith(".wav")}
    for name in photo_ids:
        for i in range(5):
            entry=by_wave[f"{Path(name).stem}_{i}.wav"]
            assert Path(entry.split("#")[0]).name==name
    print("Audio captions cross-checked against wav2capt",5*len(photo_ids),flush=True)
    return [wave_array(found[name][i]) for name in photo_ids for i in range(5)]


@torch.inference_mode()
def transcribe(models,waves,device,out):
    cache = out/"whisper_transcripts.json"
    if cache.exists():
        result = json.loads(cache.read_text(encoding="utf-8"))
        assert len(result)==len(waves)
        return result
    part=models/"whisper"
    proc=AutoProcessor.from_pretrained(part,local_files_only=True)
    model=AutoModelForSpeechSeq2Seq.from_pretrained(part,local_files_only=True,
                            dtype=torch.float16 if device=="cuda" else torch.float32).to(device).eval()
    result=[]
    for i in range(0,len(waves),24):
        inputs=proc(waves[i:i+24],sampling_rate=16000,return_tensors="pt",return_attention_mask=True)
        prediction=model.generate(input_features=inputs.input_features.to(device=device,dtype=model.dtype),
                                  attention_mask=inputs.attention_mask.to(device),
                                  max_new_tokens=64,num_beams=1,do_sample=False)
        result.extend(proc.batch_decode(prediction,skip_special_tokens=True))
        if i%240==0:
            print("Whisper",min(i+24,len(waves)),"/",len(waves),flush=True)
    cache.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    return result


@torch.inference_mode()
def direct_audio(models,waves,device):
    import wav2clip
    from wav2clip.model.encoder import ResNetExtractor

    state = torch.load(models/"wav2clip.pt", map_location="cpu", weights_only=True)
    model=ResNetExtractor(checkpoint=state, scenario="frozen", transform=True,
                          frame_length=None, hop_length=None).to(device).eval()
    result=[]
    for i, wave in enumerate(waves):
        result.append(wav2clip.embed_audio(np.ascontiguousarray(wave),model))
        if (i+1)%1000==0:
            print("Wav2CLIP",i+1,"/",len(waves),flush=True)
    return normalized(np.concatenate(result))


@torch.inference_mode()
def encode(model_path, photos, captions, device, type_name):
    if type_name == "mobileclip2":
        import open_clip

        name = "MobileCLIP2-S0"
        prep = open_clip.get_pretrained_cfg(name, "dfndr2b")
        model, _, processor = open_clip.create_model_and_transforms(
            name, pretrained=str(model_path/"open_clip_model.safetensors"), device=device,
            image_mean=prep["mean"], image_std=prep["std"],
            image_interpolation=prep["interpolation"], image_resize_mode=prep["resize_mode"])
        model.eval()
        tokenizer = open_clip.get_tokenizer(name)
        images = [duck_features(model.encode_image(torch.stack([processor(photo_tensor(raw))
                  for raw in photos[i:i+48]]).to(device))) for i in range(0,len(photos),48)]
        text = [duck_features(model.encode_text(tokenizer(captions[i:i+192]).to(device)))
                for i in range(0,len(captions),192)]
        return np.concatenate(images), np.concatenate(text)
    model=AutoModel.from_pretrained(model_path,local_files_only=True).to(device).eval()
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    camera, sentence = [], []
    for i in range(0,len(photos),48):
        inputs=processor(images=[photo_tensor(x) for x in photos[i:i+48]],return_tensors="pt")
        camera.append(duck_features(model.get_image_features(**inputs.to(device))))
    for i in range(0,len(captions),192):
        inputs=processor(text=captions[i:i+192],return_tensors="pt",padding="max_length",truncation=True,
                         max_length=64 if type_name=="siglip" else 77)
        sentence.append(duck_features(model.get_text_features(**inputs.to(device))))
    return np.concatenate(camera),np.concatenate(sentence)


def save_embeddings(path, ids, labels, image, query):
    staging = path.with_suffix(".staging.npz")
    np.savez_compressed(staging, ids=np.asarray(ids), labels=labels, image=image, query=query)
    staging.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--dataset",choices=("coco","flickr30k","flickr8k_audio"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--skip-direct",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    ids, photos, texts=zip(*groups(args.data,args.dataset),strict=True)
    counts = np.array([len(x) for x in texts]) if args.dataset!="flickr8k_audio" else np.full(len(ids),5)
    assert counts.min()>=1
    if args.dataset=="flickr8k_audio":
        waves = audio_queries(args.data,ids)
        origin_file = args.out/"audio_source.txt"
        audio_origin = "MIT archive (official MD5 verified)"
        if origin_file.exists():
            assert origin_file.read_text(encoding="utf-8").strip()==audio_origin
        origin_file.write_text(audio_origin+"\n", encoding="utf-8")
        print(audio_origin, len(waves), "test recordings", flush=True)
        captions=transcribe(args.data/"models",waves,"cuda",args.out)
    else:
        captions=[caption for row in texts for caption in row]
    labels=np.repeat(np.arange(len(ids)),counts)
    for model in args.models:
        target=args.out/f"{model}.npz"
        if target.is_file():
            continue
        image,query=encode(args.data/"models"/model,photos,captions,"cuda",model)
        save_embeddings(target, ids, labels, image, query)
        print(args.dataset,model,image.shape,query.shape,flush=True)
    direct_path = args.out/"wav2clip.npz"
    if args.dataset=="flickr8k_audio" and not args.skip_direct and not direct_path.exists():
        with np.load(args.out/"clip_b32.npz",allow_pickle=False) as f:
            image=f["image"]
        query=direct_audio(args.data/"models",waves,"cuda")
        assert query.shape==(len(labels),image.shape[1])
        save_embeddings(direct_path, ids, labels, image, query)
        print(args.dataset,"wav2clip",image.shape,query.shape,flush=True)


if __name__=="__main__":
    main()
