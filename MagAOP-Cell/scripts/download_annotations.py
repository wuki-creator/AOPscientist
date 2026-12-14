"""Download the three public Enrichr libraries, verifying the exact source snapshots."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

CHECKSUMS = {
    "GO_Biological_Process_2021": "a7eb45aaa57448b833c256a8adaf3442141722ac96b3ffd5c4e34837de5f1ce4",
    "GO_Cellular_Component_2021": "1aca1584154c6bce035dd131c47d26a5788613b4cd7585e4217ae63bbe211551",
    "GO_Molecular_Function_2021": "4de4465f7899bc6a275df73ebc289d7e1ccd27e6600c3db13b73d27844377902",
}
URL = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName="


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in CHECKSUMS.items():
        path = folder / (name + ".gmt")
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(URL + name, timeout=180) as r:
                data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Content of {name} differs from the benchmark snapshot")
        if not path.exists():
            path.write_bytes(data)
        print("Verified", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
