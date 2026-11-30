# Three-minute presentation

### 0:00–0:35 · Establish the place

This is *Stations That Never Existed*. We begin with a single image of an empty subway station. As the camera travels through it, we want the room to behave like a place with memory. A column the camera has already seen should still be there when we turn. Only the architecture that comes into view should be imagined.

### 0:35–1:15 · Show the method

We estimate depth and turn the first image into a cloud of colored points. At a new viewpoint, a z-buffer reveals where that cloud does and does not explain the image. We keep direct point hits separate from interpolated gaps. Then we use the original SDXL Base model to complete an unknown region. During denoising we continually reinstate the source latent at the appropriate noise level, and at the end we copy protected pixels back exactly.

### 1:15–2:05 · Show why geometry matters

The completed image is still only one view. We estimate depth again, fit it to the overlap, and choose the alignment by testing on held-out blocks. Points are accepted only in unknown regions and only when they agree with prior views. In the three-keyframe run, this added more than 220,000 points. The original camera reproduced its prior RGB and depth exactly. That is evidence about reprojection to a known view. It does not make the estimated 3D correct.

### 2:05–2:35 · Show the transition and failures

Text-conditioning embeddings vary with distance. Because the old geometry stays in place, a change such as Gothic ribs first appears where the camera exposes new space. Some edge generations continued the room, while other runs introduced incompatible lighting, broken tile lines, or thin floating fragments. Interpolation makes the conditioning continuous, but the visible result still arrives at discrete generation keyframes.

### 2:35–3:00 · Show the artwork

We render every film frame from the same persistent point geometry. The spheres pick up light and cast shadows. From inside they suggest an architectural surface. From the orbit shot the construction becomes visibly fragmented. The black outside is the part of the station that the camera never gave the model a reason to imagine.

# One-minute course pitch

I'm [name]. This is *Stations That Never Existed*, an empty station that expands as the camera uncovers it. We start with one SDXL image, estimate depth, and lift the image into 3D. At new views the same model completes only the missing regions. We lift those completions back into the scene only where the estimated depth agrees with earlier views. In a three-keyframe run we added more than 220,000 points while preserving the original camera’s RGB and depth exactly. We also tested varying the architectural prompt with travel distance, so newly seen areas can pick up Gothic elements while the station behind them remains. The film renders the persistent world as spheres, letting you see both the architecture and the gaps in its memory.
