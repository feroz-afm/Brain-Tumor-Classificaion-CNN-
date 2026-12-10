# Why This Project

## The problem
Brain tumors are diagnosed mainly from **MRI scans**, read slice by slice by radiologists. Telling a **glioma** from a **meningioma** or a **pituitary tumor** matters, because each type is treated differently (surgery, radiotherapy, hormonal or watch-and-wait). Reading takes expert time, and in many places, including much of Bangladesh outside the big cities, specialist radiologists and neuro-oncologists are scarce.

## What a classifier can do
A model that sorts an MRI slice into *glioma / meningioma / pituitary / no tumor* in milliseconds could:
- **triage** scans so suspicious ones are read first,
- give a **second opinion** that flags possible misses,
- help **students** learn what each tumor type looks like.

It is **not** a replacement for a radiologist (see [LIMITATIONS.md](LIMITATIONS.md)).
