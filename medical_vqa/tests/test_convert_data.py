#!/usr/bin/env python3
"""Synthetic-layout tests for convert_data.py.

Author: Qiao Huang

Regression focus: SLAKE names every image source.jpg and distinguishes
images only by parent folder (imgs/xmlabNNN/source.jpg). Conversion must
keep those images distinct end to end. Run: python test_convert_data.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import convert_data as cd


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def make_slake(root):
    """Three images, all named source.jpg, distinct contents/sizes."""
    contents = {}
    for i in (1, 2, 3):
        img = root / "imgs" / f"xmlab00{i}" / "source.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        data = (f"fake-jpeg-{i}-" * i).encode()
        img.write_bytes(data)
        contents[f"xmlab00{i}/source.jpg"] = data

    def rec(qid, img, q, a, lang="en", atype="closed"):
        return {"qid": qid, "img_name": img, "question": q, "answer": a,
                "q_lang": lang, "answer_type": atype}

    write_json(root / "train.json", [
        rec(1, "xmlab001/source.jpg", "Is there a mass?", "Yes"),
        rec(2, "xmlab001/source.jpg", "Where is it?", "left lung",
            atype="open"),
        rec(3, "xmlab002/source.jpg", "Is there a mass?", "No"),
        rec(4, "xmlab002/source.jpg", "Chinese question", "yes",
            lang="zh"),
        rec(5, "xmlab003/source.jpg", "Empty answer", ""),
    ])
    write_json(root / "val.json", [
        rec(6, "xmlab003/source.jpg", "Is there effusion?", "No"),
    ])
    write_json(root / "test.json", [
        rec(7, "xmlab002/source.jpg", "Is there a mass?", "No"),
        rec(8, "xmlab003/source.jpg", "What organ?", "liver",
            atype="open"),
    ])
    return contents


def test_slake_repeated_basename():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "slake", Path(tmp) / "data"
        contents = make_slake(root)
        report = cd.convert_slake(str(root), out, symlink=False)

        # Counts: zh + empty-answer dropped from train.
        assert report["splits"]["train"]["n"] == 3, report
        assert report["splits"]["train"]["images"] == 2, report
        assert report["splits"]["val"]["images"] == 1, report
        assert report["splits"]["test"]["images"] == 2, report
        assert report["missing_images"] == [], report

        # Three distinct copied files, flattened unique names.
        copied = sorted(p.name for p in (out / "images" / "slake").glob("*"))
        assert copied == ["xmlab001_source.jpg", "xmlab002_source.jpg",
                          "xmlab003_source.jpg"], copied
        for ref, data in contents.items():
            dest = out / "images" / "slake" / cd.copied_image_name(ref)
            assert dest.read_bytes() == data, (ref, dest)

        # Records point at their own image, not a shared one.
        train = json.loads((out / "slake_train.json").read_text())
        train_imgs = [r["images"][0] for r in train]
        assert train_imgs == ["images/slake/xmlab001_source.jpg",
                              "images/slake/xmlab001_source.jpg",
                              "images/slake/xmlab002_source.jpg"], train_imgs
        test = [json.loads(line)
                for line in (out / "slake_test.jsonl").read_text().splitlines()]
        assert [r["image"] for r in test] == [
            "images/slake/xmlab002_source.jpg",
            "images/slake/xmlab003_source.jpg"], test
    print("PASS slake repeated basename stays distinct")


def test_ambiguous_bare_basename_dies():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "slake", Path(tmp) / "data"
        make_slake(root)
        # Strip the folder from one reference: now unidentifiable.
        train = json.loads((root / "train.json").read_text())
        train[0]["img_name"] = "source.jpg"
        write_json(root / "train.json", train)
        try:
            cd.convert_slake(str(root), out, symlink=False)
        except SystemExit as e:
            assert "ambiguous" in str(e), e
        else:
            raise AssertionError("bare source.jpg reference must abort")
    print("PASS ambiguous bare basename aborts loudly")


def test_copied_name_collision_dies():
    # a/b_c.jpg and a_b/c.jpg flatten to the same copied filename.
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "raw", Path(tmp) / "data"
        for rel in ("a/b_c.jpg", "a_b/c.jpg"):
            img = root / "imgs" / rel
            img.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(rel.encode())

        def rec(qid, img):
            return {"qid": qid, "img_name": img, "question": "Q?",
                    "answer": "yes", "q_lang": "en",
                    "answer_type": "closed"}

        write_json(root / "train.json",
                   [rec(1, "a/b_c.jpg"), rec(2, "a_b/c.jpg")])
        write_json(root / "val.json", [rec(3, "a/b_c.jpg")])
        write_json(root / "test.json", [rec(4, "a_b/c.jpg")])
        try:
            cd.convert_slake(str(root), out, symlink=False)
        except SystemExit as e:
            assert "collision" in str(e), e
        else:
            raise AssertionError("flattened-name collision must abort")
    print("PASS copied-filename collision aborts loudly")


def test_vqa_rad_unique_names_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "vqa_rad", Path(tmp) / "data"
        img_dir = root / "VQA_RAD Image Folder"
        img_dir.mkdir(parents=True)
        records = []
        for i in range(1, 7):
            (img_dir / f"synpic{i}.jpg").write_bytes(f"img{i}".encode())
            records.append({
                "qid": i, "image_name": f"synpic{i}.jpg",
                "question": "Is there a mass?",
                "answer": "yes" if i % 2 else "no",
                "answer_type": "closed", "question_type": "PRES",
                "phrase_type": "test_freeform" if i > 4 else "freeform",
            })
        write_json(root / "VQA_RAD Dataset Public.json", records)
        old_val_size = cd.VQA_RAD_VAL_SIZE
        cd.VQA_RAD_VAL_SIZE = 2
        try:
            report = cd.convert_vqa_rad(str(root), out, symlink=False)
        finally:
            cd.VQA_RAD_VAL_SIZE = old_val_size
        assert report["missing_images"] == [], report
        # Copied names identical to source names (already unique).
        copied = sorted(p.name
                        for p in (out / "images" / "vqa_rad").glob("*"))
        assert copied == [f"synpic{i}.jpg" for i in range(1, 7)], copied
        test = [json.loads(line) for line in
                (out / "vqa_rad_test.jsonl").read_text().splitlines()]
        assert [r["image"] for r in test] == [
            "images/vqa_rad/synpic5.jpg",
            "images/vqa_rad/synpic6.jpg"], test
    print("PASS vqa-rad unique names unchanged")


def test_normalize_image_ref():
    assert cd.normalize_image_ref("xmlab102/source.jpg") == \
        "xmlab102/source.jpg"
    assert cd.normalize_image_ref("synpic39086.jpg") == "synpic39086.jpg"
    assert cd.normalize_image_ref("./imgs\\xmlab1\\source.jpg") == \
        "imgs/xmlab1/source.jpg"
    assert cd.copied_image_name("xmlab102/source.jpg") == \
        "xmlab102_source.jpg"
    assert cd.copied_image_name("synpic39086.jpg") == "synpic39086.jpg"
    print("PASS normalize_image_ref / copied_image_name")


if __name__ == "__main__":
    test_normalize_image_ref()
    test_slake_repeated_basename()
    test_ambiguous_bare_basename_dies()
    test_copied_name_collision_dies()
    test_vqa_rad_unique_names_unchanged()
    print("All convert_data tests passed.")
