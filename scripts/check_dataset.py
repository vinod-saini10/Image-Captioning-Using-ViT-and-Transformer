from collections import Counter
from src import config as C
from src.data import load_annotations
def main():
    print("Images:",C.IMAGE_DIR); print("Annotations:",C.ANNOTATION_FILE)
    ann=load_annotations(C.ANNOTATION_FILE)
    found={n:c for n,c in ann.items() if (C.IMAGE_DIR/n).is_file()}
    print("Annotation records:",len(ann),"| Matched image files:",len(found),"| Missing:",len(ann)-len(found))
    print("Captions/image distribution:",dict(Counter(map(len,found.values()))))
    for n,c in list(found.items())[:3]: print(n,"=>",c[:2])
    if not found: raise SystemExit("No match. Correct config paths and inspect annotation format.")
if __name__=="__main__": main()
