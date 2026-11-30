# Stations That Never Existed

**Spatially Persistent Architectural Generation through Geometry-Conditioned Diffusion and Semantic Drift**

*A station remembers the parts we have already seen. What lies outside the frame is still being imagined.*

**Question.** Can a 2D diffusion model extend a single remembered view into a persistent 3D place without repainting what the camera has already seen?

**Method.** Generate one station with SDXL Base, estimate depth, and lift it into 3D. Reproject it as the camera travels. Denoise only geometrically unknown parts of selected views, align their estimated depths to direct overlap, and retain only points that pass prior-view and spatial checks. Drive new regions with distance-scheduled text embeddings. Render the resulting world as physically shaded spheres.

**What to show.** Initial station → reprojection and mask → generated edge → accepted geometry. Pair an interior view with the external orbit so the audience can see the discontinuous construction. Use the measured values in [Results](results.md) and label overlap depth as model-estimated.

**Takeaway.** Previously established views can remain fixed while new surfaces extend the world. The most visible failures occur where monocular depth extrapolates beyond its overlap and when new points become sparse near occlusion edges.
