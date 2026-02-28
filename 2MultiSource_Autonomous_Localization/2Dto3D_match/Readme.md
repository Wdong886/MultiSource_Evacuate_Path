# Person Location Estimation & Point Cloud Cluster Retrieval
A Windows 10-based project integrating **point cloud cluster retrieval** and **person location estimation**, powered by Stable Diffusion v1.5 and ControlNet Depth models.

## 📋 Project Overview
This project provides two core functionalities for computer vision and 3D perception tasks, leveraging depth-aware generation and image similarity matching technologies:
- **Point Cloud Cluster Retrieval**: Implemented via `Image_similarity_detector.py` – Retrieve target point cloud clusters by matching the similarity of reference images and point cloud feature data.
- **Person Location Estimation**: Implemented via `Main.py` – Estimate the spatial 3D coordinates of individuals using the Stable Diffusion v1.5 model and ControlNet Depth's depth perception capability.

## 🚀 Environment Setup
### Prerequisites
- Operating System: Windows 10 (64-bit, fully updated)
- Python Version: 3.8 ~ 3.10 (recommended, ensuring compatibility with PyTorch, Diffusers, and other dependent libraries)
- GPU Requirement: NVIDIA GPU with CUDA support (≥ 8GB VRAM, mandatory for model inference acceleration; non-NVIDIA GPUs are not supported)
- CUDA Version: 11.6 ~ 12.1 (must match the installed PyTorch version; check via `nvidia-smi` command in Command Prompt)
- Dependencies: All required packages are listed in `requirements.txt`

### Step 1: Install Dependencies
1. Clone this repository to your local machine (replace `your-username` and `your-repo-name` with your GitHub username and repository name):
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```
2. Create and activate a Python virtual environment (optional but highly recommended to avoid dependency conflicts):
   ```bash
   # Create virtual environment
   python -m venv venv
   # Activate virtual environment (Windows 10 command)
   venv\Scripts\activate
   ```
3. Install all required packages via `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
   > 💡 Note: If you encounter issues with PyTorch GPU installation (e.g., "CUDA not available"), install the PyTorch version matching your CUDA version via the [official PyTorch website](https://pytorch.org/get-started/locally/). Example for CUDA 11.8:
   > ```bash
   > pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   > ```

## 📥 Model Download
The project relies on two pre-trained models from the Hugging Face Hub. You can choose auto-download (for network access to Hugging Face) or manual download (for offline use).

### Required Models
| Model Name                  | Hugging Face Repository Link                          | Purpose                                  |
|------------------------------|-------------------------------------------------------|------------------------------------------|
| Stable Diffusion v1.5        | [runwayml/stable-diffusion-v1-5](https://huggingface.co/runwayml/stable-diffusion-v1-5) | Core image generation model              |
| ControlNet Depth Model       | [lllyasviel/sd-controlnet-depth](https://huggingface.co/lllyasviel/sd-controlnet-depth) | Depth perception and spatial constraint  |

### Download Methods
#### Method 1: Auto-download via Code (Recommended)
When you run `Main.py` or `Image_similarity_detector.py` for the first time, the `diffusers` library will automatically download the models to the local Hugging Face cache directory (default path: `C:\Users\<Your Windows Username>\.cache\huggingface\hub`). No manual operation is required – just ensure your network can access Hugging Face.

#### Method 2: Manual Download (For Offline Use or Network Restrictions)
1. Install Git LFS (required for downloading large model files): Download from [Git LFS Official Website](https://git-lfs.com/), then run the installer and follow the default steps to complete installation.
2. Open Command Prompt (CMD) and navigate to your project root directory, then create a model storage folder and clone the models:
   ```bash
   # Create model directories
   mkdir -p ./models/stable-diffusion-v1-5 ./models/sd-controlnet-depth
   
   # Clone Stable Diffusion v1.5 (requires Git LFS)
   git lfs clone https://huggingface.co/runwayml/stable-diffusion-v1-5 ./models/stable-diffusion-v1-5
   
   # Clone ControlNet Depth Model (requires Git LFS)
   git lfs clone https://huggingface.co/lllyasviel/sd-controlnet-depth ./models/sd-controlnet-depth
   ```
3. Modify the model path in the code: Open `Main.py` and `Image_similarity_detector.py`, find the `model_name_or_path` parameter, and replace it with your local model directory (e.g., `./models/stable-diffusion-v1-5` for Stable Diffusion v1.5, `./models/sd-controlnet-depth` for ControlNet Depth).

## 🏃 Quick Start
After completing the environment setup and model preparation, run the following commands in the project root directory (ensure the virtual environment is activated: terminal shows `(venv)` prefix).

### 1. Point Cloud Cluster Retrieval
Run the script to retrieve point cloud clusters matching the reference image:
```bash
python Image_similarity_detector.py
```
> ℹ️ Input Requirements:
> - Reference images: `.jpg`/`.png` format, placed in the `./input/images/` directory (create the folder if it doesn't exist)
> - Point cloud data: `.ply`/`.pcd` format, placed in the `./input/point_clouds/` directory
> - Output: Retrieved matching point cloud clusters (saved in `./output/retrieved_clusters/`) and similarity score report

### 2. Person Location Estimation
Run the main script to estimate the 3D location of individuals:
```bash
python Main.py
```
> ℹ️ Input Requirements:
> - Depth images/RGB-D data: `.jpg`/`.png` format (depth channel required), placed in the `./input/depth_images/` directory
> - Output: Estimated 3D coordinates (saved in `./output/location_results.csv`) and visualization of spatial positions (saved in `./output/visualizations/`)

## 📌 Core Features
| Script Name                  | Core Functionality                          | Key Technologies                          | Application Scenarios                          |
|------------------------------|---------------------------------------------|-------------------------------------------|------------------------------------------------|
| `Image_similarity_detector.py` | Image-based point cloud cluster retrieval   | Image feature extraction, similarity matching | 3D object retrieval, point cloud database query, industrial inspection |
| `Main.py`                    | Person 3D spatial location estimation        | Stable Diffusion, ControlNet Depth, 3D positioning | Indoor positioning, video surveillance, robotics navigation, smart spaces |

## ⚠️ Notes & Troubleshooting
1. **GPU & CUDA Issues**:
   - Check CUDA version: Run `nvidia-smi` in CMD to confirm the CUDA version (e.g., 11.8, 12.1)
   - "CUDA out of memory": Reduce the input image resolution (modify `image_size` parameter in the script) or batch size (set to 1)
   - "CUDA is not available": Ensure NVIDIA GPU drivers are installed, and PyTorch is the GPU version (not CPU-only)

2. **Model Download Failures**:
   - If Hugging Face is inaccessible, use a proxy or switch to manual download (Method 2)
   - Git LFS download error: Reinstall Git LFS and run `git lfs install` in CMD before cloning models

3. **Dependency Conflicts**:
   - Upgrade pip first: `pip install --upgrade pip`
   - If a package fails to install, install it individually (e.g., `pip install diffusers==0.24.0`)
   - Windows-specific missing dependencies: Install [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (check "Desktop development with C++" during installation)

4. **Data Format Issues**:
   - Ensure point cloud files are in standard `.ply`/`.pcd` format (avoid custom extensions)
   - Depth images must contain valid depth information (not RGB-only images); use tools like Open3D to verify data integrity

## 🙏 Acknowledgements
- This project uses the [Stable Diffusion v1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5) model developed by RunwayML.
- The ControlNet Depth model is sourced from [lllyasviel/sd-controlnet-depth](https://huggingface.co/lllyasviel/sd-controlnet-depth) (thanks to the ControlNet open-source community).
- Thanks to the open-source frameworks: [PyTorch](https://pytorch.org/), [Diffusers](https://huggingface.co/docs/diffusers/index), [Open3D](http://www.open3d.org/), and [NumPy](https://numpy.org/).

