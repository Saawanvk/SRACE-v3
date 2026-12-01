import zipfile
import os
import collections

zip_path = os.path.expandvars(
    r"%USERPROFILE%\Downloads\AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo.zip"
)

root = "AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/"

with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()

    labels = [
        n for n in names
        if n.startswith(root + "Labels/") and n.endswith(".txt")
    ]

    images = set(
        n for n in names
        if n.startswith(root + "Frames/") and n.endswith(".jpg")
    )

    counts = collections.Counter()
    sequences = collections.Counter()
    paired = 0

    for label in labels:
        image = root + "Frames/" + label.split("/Labels/")[1].replace(
            ".txt", ".jpg"
        )

        if image not in images:
            continue

        paired += 1
        sequence = label.split("/")[-2]
        sequences[sequence] += 1

        content = z.read(label).decode("utf-8")

        for line in content.splitlines():
            if line.strip():
                counts[line.split()[0]] += 1

    print("Label files:", len(labels))
    print("Matched image-label pairs:", paired)
    print("Class annotation counts:", dict(counts))
    print("Sequences:", len(sequences))
    print("Frames per sequence:", dict(sequences))