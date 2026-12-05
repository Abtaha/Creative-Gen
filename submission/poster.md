# Stations That Never Existed

Team 20: Muhammad Abtaha Farooq, Nurdaulet Absattarov, Alexandru Vlad Ioan.

## Question
Can one image become a station you can move through without repainting what you have already seen?

## Artwork
The LEGO-style spiral samples ceiling tile colors and positions from the generated point cloud. The brick walls and tracks are procedural Blender geometry. Prompt embeddings blend from subway to Gothic cathedral to warehouse; changes enter only in newly visible areas.

## Method
Start with one SDXL image and lift it into 3D with Depth Anything V2. At each proposed camera step, reproject the known points and find gaps. SDXL completes only the mask. Align the estimated depth on held-out overlap and fuse only points that pass consistency checks. Accepted geometry and colors stay fixed.

## Results
- At the same terminal camera pose, unknown coverage fell from **40.59%** in the initial point cloud to **12.98%** after three keyframes in the fixed-prompt run. That is **27.61 percentage points** less missing coverage, not a depth-accuracy measurement.
- The separate long run accepted **14 keyframes**, reached **5.08 m**, and retained **2.32 million points**. Gothic ribs emerge, but cracks and incomplete surfaces remain.
