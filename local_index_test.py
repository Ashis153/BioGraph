import os
from graph_vector_store import KnowledgeSystem

# Update these paths if your files are in a different location
file1 = r"C:\Users\ashis\Downloads\hetionet-v1.0-metagraph.json"
file2 = r"C:\Users\ashis\Downloads\summary-PMCOpenA.txt"

if __name__ == "__main__":
    ks = KnowledgeSystem()

    files = []
    for p in (file1, file2):
        if not os.path.exists(p):
            print(f"File not found: {p}")
            continue
        f = open(p, "rb")
        files.append(f)

    if not files:
        print("No files to index. Update paths in local_index_test.py")
    else:
        count = ks.index_uploaded_files(files)
        print(f"Indexed {count} vector points from {len(files)} files.")

    for f in files:
        try:
            f.close()
        except Exception:
            pass
