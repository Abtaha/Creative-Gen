"""Populate the official poster and build the companion A4 write-up."""
import argparse
import os
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from xml.sax.saxutils import escape

fontdir = Path(os.environ.get("CREATIVEGEN_FONT_DIR", "/usr/share/fonts/truetype/liberation"))
for name, filename in [("TeamSerif", "LiberationSerif-Regular.ttf"),
                       ("TeamSerifBold", "LiberationSerif-Bold.ttf"),
                       ("TeamSerifItalic", "LiberationSerif-Italic.ttf"),
                       ("TeamSerifBoldItalic", "LiberationSerif-BoldItalic.ttf"),
                       ("TeamMono", "LiberationMono-Regular.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(fontdir / filename)))
pdfmetrics.registerFontFamily("TeamSerif", normal="TeamSerif", bold="TeamSerifBold",
                              italic="TeamSerifItalic", boldItalic="TeamSerifBoldItalic")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--template", required=True, type=Path, help="Cleared PDF export of the official poster template.")
parser.add_argument("--figures", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--team", default="TEAM_ID")
parser.add_argument("--members", default="[Teammate names and student IDs]")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
members = escape(args.members)
authors = "; ".join(part.split(" (")[0].strip() for part in args.members.split("·"))
blue = colors.HexColor("#064486")
ink = colors.HexColor("#222b37")
muted = colors.HexColor("#4d596a")
title = "Stations That Never Existed"
subtitle = "Geometry-conditioned diffusion for a persistent fictional subway station"

def para(c, x, top, width, text, size, *, leading=None, font="TeamSerif", color=ink, align=None):
    style = ParagraphStyle("copy", fontName=font, fontSize=size, leading=leading or size*1.22, textColor=color)
    if align is not None:
        style.alignment = align
    p = Paragraph(text, style)
    _, height = p.wrap(width, 9000)
    p.drawOn(c, x, top-height)
    return top-height

def picture(c, name, x, top, width):
    image = ImageReader(args.figures / (name + ".jpg"))
    w, h = image.getSize()
    height = width * h / w
    c.drawImage(image, x, top-height, width, height)
    return top-height

def make_poster():
    template = PdfReader(args.template)
    base = template.pages[0]
    width, height = float(base.mediabox.width), float(base.mediabox.height)
    layer = BytesIO()
    c = Canvas(layer, pagesize=(width,height))
    c.scale(width/1200, height/600)

    def p(x, y, w, content, size=14, **kwargs):
        return 600-para(c, x, 600-y, w, content, size, **kwargs)

    def im(name, x, y, w):
        return 600-picture(c, name, x, 600-y, w)

    def sub(x, y, w, label):
        return p(x,y,w,label,14,font="TeamSerifBold",color=blue)

    p(14, 14, 152, "KAIST<br/>AIC313<br/>Project<br/>Fall 2026", 16, leading=16, font="TeamSerifBold", color=blue, align=TA_CENTER)
    p(160, 20, 880, title, 29, font="TeamSerifBold", color=colors.black, align=TA_CENTER)
    p(160, 59, 880, members, 17, font="TeamSerifBold", color=blue, align=TA_CENTER)
    p(1050, 24, 133, "Team ID<br/>" + escape(args.team), 18, font="TeamSerifBold", color=blue, align=TA_CENTER)

    p(21, 144, 358, "Can one image become a station you can move through without repainting what you have already seen?", 14)
    im("lego", 94.5, 184, 211)
    p(21, 304, 358, "<b>LEGO-style spiral.</b> Ceiling tiles sample positions and colors from the generated point cloud. Brick walls and tracks are procedural Blender geometry.", 10.2, color=muted)

    sub(21, 368, 358, "Keep one shared 3D scene")
    p(21, 388, 358, "Start with one SDXL image and lift it into 3D with Depth Anything V2. New views add points; previously accepted geometry and colors stay fixed.", 12.8)
    sub(21, 441, 358, "Change the architecture with distance")
    p(21, 460, 358, "Blend prompt embeddings from subway to Gothic cathedral to warehouse. Only newly visible areas receive the new style.", 12.8)
    p(23, 505, 352, "<b>References</b><br/>Podell et al. (2023), SDXL. Yang et al. (2024), Depth Anything V2.<br/>Höllein et al. (2023), Text2Room. Lugmayr et al. (2022), RePaint.", 10.5)

    im("method", 503, 145, 194)
    sub(421, 475, 358, "How one camera step adds geometry")
    p(421, 496, 358, "<b>1. Reproject:</b> Render known points and mark pixels with no coverage.<br/><b>2. Complete:</b> SDXL fills the mask; the known pixels are preserved.<br/><b>3. Fuse:</b> Align estimated depth on held-out overlap, then add only points that pass consistency checks.", 12.5)

    sub(821, 145, 358, "Matched viewpoint: how much is still unseen?")
    im("matched-initial", 821, 168, 163)
    im("matched-expanded", 1003, 168, 163)
    p(821, 336, 172, "<b>40.59% unknown</b><br/>Initial point cloud", 13.5)
    p(1003, 336, 174, "<b>12.98% unknown</b><br/>After three keyframes", 13.5)
    p(821, 372, 357, "<b>27.61 percentage points less missing coverage</b> at the same camera pose. This measures coverage, not depth accuracy.", 11.4, color=muted)
    sub(821, 411, 358, "Separate long run: 14 accepted keyframes")
    im("growth", 821, 433, 356)
    p(821, 537, 357, "The world grew to <b>2.32 million points</b> over <b>5.08 m</b> of camera travel. Gothic ribs emerge, but cracks and incomplete surfaces remain.", 12.8)

    c.showPage()
    c.save()
    layer.seek(0)
    writer = PdfWriter()
    writer.add_page(base).merge_page(PdfReader(layer).pages[0])
    writer.add_metadata({"/Title": title + " - CreativeGen poster", "/Author": authors})
    with (args.output / f"Team_{args.team}_poster.pdf").open("wb") as stream:
        writer.write(stream)

def make_report():
    w,h = A4
    m=49
    span=w-2*m
    c=Canvas(str(args.output / f"Team_{args.team}_writeup.pdf"),pagesize=A4)
    c.setTitle(title + " - CreativeGen write-up")
    c.setAuthor(authors)
    page=1
    y=h-50

    def p(t, size=10.8, *, gap=8, font="TeamSerif", color=ink):
        nonlocal y
        y=para(c,m,y,span,t,size,leading=size*1.3,font=font,color=color)-gap

    def section(t):
        nonlocal y
        y-=3
        p(t,15,gap=5,font="TeamSerifBold",color=blue)

    def fig(name,width,caption):
        nonlocal y
        y=picture(c,name,m+(span-width)/2,y,width)-5
        p(caption,9.4,gap=10,color=muted)

    def pair(items, width=242):
        nonlocal y
        ww=min(width,(span-12)/2)
        bottom=y
        for i,(name,caption) in enumerate(items):
            x=m+(span-(2*ww+12))/2+(ww+12)*i
            base=picture(c,name,x,y,ww)-5
            bottom=min(bottom,para(c,x,base,ww,caption,9.4,color=muted))
        y=bottom-10

    def next_page():
        nonlocal page,y
        if y < 48:
            raise ValueError(f"Report page {page} overflows (bottom {y:.1f}).")
        c.setStrokeColor(colors.HexColor("#d2d9e2"))
        c.line(m,42,w-m,42)
        c.setFillColor(muted)
        c.setFont("TeamSerif",9)
        c.drawString(m,29,"KAIST AIC313/CS378 CreativeGen, Fall 2026")
        c.drawRightString(w-m,29,str(page))
        c.showPage()
        page+=1
        y=h-50

    p(title,27,gap=2,font="TeamSerifBold",color=colors.black)
    p(subtitle,14,gap=8,color=blue)
    p(f"Team {escape(args.team)}  ·  {members}",11,gap=14,font="TeamSerifBold")
    section("Artwork")
    p("An empty subway station extends as the camera uncovers it. The familiar rhythm of fluorescent lights and concrete columns gives way to Gothic ribs and taller windows. The color study first shows the station from within, then moves close enough to see individual spheres. The exterior orbit exposes the open edges of the reconstruction.")
    pair([("interior","Figure 1a. Glazed interior, color study frame 25."),
          ("exterior","Figure 1b. Exterior orbit, color study frame 35.")])
    p("The spheres make missing surfaces visible as gaps. We use per-point spacing, generation provenance, and confidence to set sphere radii and material response. Cooler original samples and warmer later additions help mark where the station was extended. Blender lights the stored points as geometry, and FFmpeg encodes the shots.")
    p("The LEGO-style spiral is a separate stylization of the same world. We sample the ceiling point positions and colors into a tiled relief and four plastic swatches. The walls, rails, platforms, and studs are procedural Blender primitives. A helical warp turns the repeating station bay into a toy-scale loop. No new model was trained.")
    fig("lego",208,"Figure 1c. Frame 1 of the LEGO-style spiral, rendered using the saved full-run point cloud.")
    section("From a single image to a point world")
    p("SDXL Base [1] generates a 1024 × 1024 station with seed 42. Depth Anything V2 [2] estimates indoor depth. Given pixel (u, v), axial depth Z, and camera intrinsics, the camera-space point is ((u − c<sub>x</sub>)Z/f<sub>x</sub>, (v − c<sub>y</sub>)Z/f<sub>y</sub>, Z). The camera-to-world transform places the sample in a shared frame. We assume a horizontal field of view of 70°.")
    p("At each proposed view, a z-buffer keeps the closest sample per pixel. A simple, depth-consistent splatting pass fills small sampling gaps; see [6] for background. We track direct hits, splat fills, and unknown pixels separately, then extend the mask for coherent gaps only into low-confidence regions.")
    next_page()

    section("Complete only the newly visible regions")
    p("The masked SDXL Euler loop encodes the projected RGB once. At every denoising step it reinstates known reference latents at the scheduler’s current noise level, using one fixed reference-noise realization. Mixed latent cells receive fractional conditioning. Final pixel-space compositing copies protected pixels exactly.")
    p("We predict depth again for the completed view and fit it on direct, unedited overlap. The candidates are raw depth, scale-only depth, affine depth, and affine inverse depth. Robust regression limits outlier influence. Held-out spatial blocks guide selection with positivity and residual checks.")
    p("We lift edited samples from the original unknown region, reject depth edges and prior-view conflicts, and deduplicate the remaining points by voxel. Camera proposals with inadequate overlap are shortened or skipped. A rejected generation leaves the previous checkpoint active.")
    fig("method",230,"Figure 2. The translated-yaw example follows the source image through masking, completion, and incorporation into the shared cloud.")
    section("Change the prompt along the camera path")
    p("At distance s, interpolate the positive token and pooled SDXL embeddings between adjacent prompt waypoints. The main run remaps the interpolation weight with 3t² − 2t³. The unconditional embedding and size conditioning stay fixed. Sequence A uses subway, Gothic cathedral, and warehouse waypoints at 0, 1.65, and 3.80 m.")
    next_page()

    section("Measured results and limits")
    pair([("matched-initial","Figure 3a. Initial cloud, 40.59% unknown."),
          ("matched-expanded","Figure 3b. After three keyframes, 12.98% unknown.")], width=194)
    p("Figure 3 uses the same terminal camera for both renders. The fixed-prompt run grew from 1,048,576 to 1,269,690 points. The longer smoothstep run accepted 14 keyframes, stored 2,319,838 points, and reached 5.08 m. Its peak CUDA allocation was 10.78 GiB on a 20 GB A100 vGPU, including rejected attempts.")
    fig("growth",475,"Figure 4. Full-run keyframes 1, 3, 6, and 14 show the progression. Late views expose gaps and clipped surfaces.")
    p("In three one-step tests, selected depth alignment reduced held-out mean absolute error from 1.249 to 0.535 m, 0.641 to 0.386 m, and 2.203 to 0.851 m. The comparison uses prior estimated geometry. Exact reconstruction of the original camera view checks preservation at that view. Late overlap errors, thin fragments, and lighting seams remain visible.")
    p("The matched short runs use one seed station. Linear and smoothstep conditioning introduced ribs earlier than abrupt switching in this experiment. The qualitative comparison leaves open whether either interpolation improves results more generally.")
    section("Sample selection and disclosures")
    p("The displayed pipeline example is the 1024-pixel translated-yaw case from a 25-case sweep using seeds 7, 42, and 123. It shows a coherent edge completion and accepted geometry. The main smoothstep world used 20 diffusion attempts and accepted 14. Figure 4 samples early, middle, and final stages. Figure 1 shows the glazed interior, exterior orbit, and the first frame of the LEGO spiral.")
    p("See the sample ledger for seeds. We used no new training or external image or mesh assets. Muhammad Abtaha Farooq chose the LEGO style, scene objects, and rough layout. Codex suggested some placements and assisted with the Blender implementation, text-prompt brainstorming, and documentation.")
    next_page()

    section("Reproduction")
    p("Extract the submission ZIP and open the <b>CreativeGen/</b> folder. <b>REPRODUCE.md</b> gives the exact environment and commands. Download SDXL Base and Depth Anything V2 from the cited model cards. Install the matching CUDA PyTorch wheel, the pinned Python dependencies, Blender, and FFmpeg.")
    p("<b>1.</b> Generate the station with <font face='TeamMono'>main.py</font> using seed 42, 30 steps, guidance 7, and the default 1024-pixel resolution.<br/><b>2.</b> Run <font face='TeamMono'>phase3.py</font> and <font face='TeamMono'>phase4.py</font> for the translated-yaw example. Run <font face='TeamMono'>world.py</font> with <font face='TeamMono'>configs/minimal.json</font> for the matched view and <font face='TeamMono'>configs/full.json</font> with smoothstep conditioning for the long run.<br/><b>3.</b> Render the full cloud with the color-study preset in <font face='TeamMono'>render_film.py</font>. Use <font face='TeamMono'>rebuild_submission_figures.py</font> to rebuild the original evidence figures and <font face='TeamMono'>station_loop.py</font> for the LEGO variant.")
    p("The archive includes generated checkpoints and figure inputs for checking the submitted views without rerunning diffusion. Frozen outputs document this particular run. CUDA and Blender versions for the measurements are listed in the reproduction guide.")
    section("Related work")
    p("Text2Room [3] and Infinite Nature [5] also alternate completion with an explicit geometric representation. Our implementation uses append-only point samples, distance-scheduled text conditioning, and a sphere-rendered film. The reference-latent update adapts the known-region conditioning idea in RePaint [4] to SDXL Base and its Euler schedule.")

    section("References and implementation resources")
    refs = [
        ("[1] Podell et al. SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. 2023.",
         [("Paper","https://arxiv.org/abs/2307.01952"),("SDXL Base checkpoint","https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0")]),
        ("[2] Yang et al. Depth Anything V2. NeurIPS, 2024.",
         [("Paper","https://arxiv.org/abs/2406.09414"),("Metric Indoor Small checkpoint","https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"),("Upstream weights","https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small")]),
        ("[3] Höllein et al. Text2Room: Extracting Textured 3D Meshes from 2D Text-to-Image Models. ICCV, 2023.",
         [("Paper","https://openaccess.thecvf.com/content/ICCV2023/papers/Hollein_Text2Room_Extracting_Textured_3D_Meshes_from_2D_Text-to-Image_Models_ICCV_2023_paper.pdf")]),
        ("[4] Lugmayr et al. RePaint: Inpainting Using Denoising Diffusion Probabilistic Models. CVPR, 2022.",
         [("Paper","https://openaccess.thecvf.com/content/CVPR2022/html/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.html")]),
        ("[5] Liu et al. Infinite Nature: Perpetual View Generation of Natural Scenes from a Single Image. ICCV, 2021.",
         [("Paper","https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Infinite_Nature_Perpetual_View_Generation_of_Natural_Scenes_From_a_ICCV_2021_paper.html")]),
        ("[6] Zwicker et al. Surface Splatting. SIGGRAPH, 2001.",
         [("Paper","https://www.merl.com/publications/TR2001-20")]),
        ("Implementation tools.", [(name,url) for name,url in (
            ("PyTorch","https://pytorch.org/"),("Diffusers","https://huggingface.co/docs/diffusers/"),
            ("Transformers","https://huggingface.co/docs/transformers/"),("Open3D","https://www.open3d.org/"),
            ("NumPy","https://numpy.org/"),("Pillow","https://python-pillow.org/"),
            ("Accelerate","https://huggingface.co/docs/accelerate/"),("Safetensors","https://huggingface.co/docs/safetensors/"),
            ("Blender","https://docs.blender.org/manual/en/5.2/render/"),("FFmpeg","https://ffmpeg.org/"))]),
        ("Course material.", [("CreativeGen assignment and templates","https://generative-models.kaist.ac.kr/creativegen/")]),
    ]
    for desc,links in refs:
        links_text = " · ".join(f'<link href="{url}" color="#064486">{name}</link>' for name,url in links)
        p(desc+"<br/>"+links_text,10,gap=7)
    next_page()
    c.save()

make_poster()
make_report()
