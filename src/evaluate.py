import json,torch
from torch.utils.data import DataLoader
from nltk.translate.bleu_score import corpus_bleu,SmoothingFunction
from . import config as C
from .data import load_annotations,ImageDataset,tokenize
from .inference import load_model
from .decoding import generate

def main():
    splits=json.loads(C.SPLIT_FILE.read_text(encoding="utf-8")); ann=load_annotations(C.ANNOTATION_FILE)
    names=[n for n in splits["test"] if n in ann and (C.IMAGE_DIR/n).is_file()]
    if not names: raise RuntimeError("No test images found.")
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model,v=load_model(C.BEST_CHECKPOINT,dev)
    refs=[]; hyps=[]; rows=[]
    for batch,ns in DataLoader(ImageDataset(C.IMAGE_DIR,names),batch_size=1):
        name=ns[0]; batch=batch.to(dev)
        with torch.no_grad(): pred=generate(model,model.encode_image(batch),v,"beam",C.MAX_LENGTH,C.BEAM_WIDTH,C.LENGTH_PENALTY)
        refs.append([tokenize(x) for x in ann[name]]); hyps.append(tokenize(pred))
        rows.append({"image":name,"prediction":pred,"references":ann[name]})
    sm=SmoothingFunction().method1
    scores={f"BLEU-{n}":float(corpus_bleu(refs,hyps,weights=tuple([1/n]*n),smoothing_function=sm)) for n in range(1,5)}
    print("Test images:",len(names))
    for k,x in scores.items(): print(k,":",round(x,4))
    (C.ARTIFACT_DIR/"test_results.json").write_text(json.dumps({"scores":scores,"examples":rows},indent=2),encoding="utf-8")
if __name__=="__main__": main()
