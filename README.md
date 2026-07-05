
# CIFAR-10 Inference Server (FastAPI + Docker + EC2)

A production-style HTTP inference server for a CIFAR-10 image classifier. It wraps a trained CNN, exported to ONNX, behind a FastAPI endpoint, packages the whole service into a Docker container, and deploys to an AWS EC2 instance. Upload any image over HTTP and receive the predicted class with per-class confidence scores as JSON.

This is the final stage of a three-repository bridge project that takes a model from training all the way to a live deployed service:

```
PyTorch training  ->  ONNX export  ->  C++ inference  ->  [FastAPI  ->  Docker  ->  EC2]
   cifar10-cnn         cifar10-cnn       cifar10-cpp              cifar10-server
```

Companion repositories:

- [cifar10-cnn](https://github.com/INKiE1911/cifar10-cnn) trains the CNN in PyTorch, diagnoses its internals, and exports the ONNX model this server loads.
- [cifar10-cpp](https://github.com/INKiE1911/cifar10-cpp) proves the exported model runs correctly from native C++ with ONNX Runtime, with scores verified against the Python reference.

Every stage of the pipeline produces the identical scores on the same test image. That end-to-end verification is the backbone of the project.

## Table of Contents

1. [What This Server Does](#what-this-server-does)
2. [Why an HTTP API](#why-an-http-api)
3. [Architecture](#architecture)
4. [Why Python Serving After C++ Inference](#why-python-serving-after-c-inference)
5. [The Endpoints](#the-endpoints)
6. [Preprocessing Inside the Endpoint](#preprocessing-inside-the-endpoint)
7. [Why the Model Loads Once](#why-the-model-loads-once)
8. [Docker Explained](#docker-explained)
9. [The Dockerfile Line by Line](#the-dockerfile-line-by-line)
10. [EC2 Deployment](#ec2-deployment)
11. [Verification Across the Whole Pipeline](#verification-across-the-whole-pipeline)
12. [Project Structure](#project-structure)
13. [Run Locally](#run-locally)
14. [Run With Docker](#run-with-docker)
15. [Deploy to EC2](#deploy-to-ec2)
16. [Configuration](#configuration)

## What This Server Does

A client sends an image to the `/predict` endpoint. The server reads the image bytes, converts and resizes them to the 32x32 RGB format the model expects, applies the exact normalization used during training, runs a forward pass through the ONNX model, and returns JSON containing the predicted class and the raw score for each of the ten CIFAR-10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

Example response for the bundled test image (a cat):

```json
{
  "predicted_class": "cat",
  "confidence_scores": {
    "airplane": -1.481,
    "automobile": -3.036,
    "bird": -9.701,
    "cat": 7.313,
    "deer": -8.940,
    "dog": -0.341,
    "frog": -10.084,
    "horse": -2.854,
    "ship": -2.663,
    "truck": -3.823
  }
}
```

## Why an HTTP API

A model that only runs as a local script can only be used by the person sitting at that machine. Wrapping it in an HTTP server turns it into a service: any client, from any language, on any machine, can send a request and get a prediction back. This is how every deployed ML system works in practice. There is always a model running behind a server, and clients talk to it over HTTP.

The mechanics are simple. HTTP is a request-response protocol. The client sends a request with a method (GET to fetch something, POST to submit data), a URL path (which endpoint), and optionally a body (here, the image file). The server replies with a status code (200 for success) and a body (here, the prediction as JSON).

```
Client                              Server
  |                                   |
  |  POST /predict  (image file) ---> |
  |                                   |  decode image
  |                                   |  preprocess
  |                                   |  ONNX forward pass
  |                                   |  argmax + format JSON
  |  <---  200  {"predicted_class"..} |
```

## Architecture

```
                +--------------------------------------+
                |            EC2 instance              |
                |  +--------------------------------+  |
 HTTP request   |  |        Docker container        |  |
 ------------------>  uvicorn (ASGI server)         |  |
                |  |     -> FastAPI app             |  |
                |  |        -> PIL image decode     |  |
                |  |        -> numpy preprocessing  |  |
                |  |        -> ONNX Runtime session |  |
 JSON response  |  |        <- scores + argmax      |  |
 <------------------                                |  |
                |  +--------------------------------+  |
                +--------------------------------------+
```

Three nested layers, each with one job. FastAPI handles HTTP: routing, file upload parsing, JSON serialization. ONNX Runtime executes the model. Docker freezes the entire environment so it runs identically everywhere. EC2 provides the machine on the public internet.

## Why Python Serving After C++ Inference

The previous stage of this project implemented inference in native C++ and verified it byte-for-byte against Python. So why does the server use Python?

Because the engineering tradeoff points that way. ONNX Runtime's Python package is a thin binding over the same C++ engine, so the model execution itself runs at native speed either way. What differs is everything around it: HTTP handling, multipart file uploads, JSON serialization, request validation. FastAPI gives all of that in a few lines; doing it in C++ means pulling in and wiring a C++ web framework for no measurable gain, because the bottleneck is the model, not the framework.

The C++ stage was still worth building. It proved the exported model is portable beyond Python, forced explicit handling of memory layout, dtype, and preprocessing that Python hides, and it is the right path when the host system is C++ (trading systems, embedded, game engines). Knowing both paths, and choosing the pragmatic one for serving, is the point.

## The Endpoints

`GET /` is a health check. It returns a small JSON status so that load balancers, uptime monitors, or a human with a browser can confirm the service is alive without running inference.

`POST /predict` accepts a multipart file upload, runs the full preprocess-infer-postprocess cycle, and returns the prediction. It is declared `async` so the server can handle other requests while waiting on file I/O.

FastAPI also auto-generates interactive documentation at `/docs`. It reads the endpoint signatures and builds a browser UI where you can upload an image and execute the request directly, with no curl needed. This comes for free from the framework.

## Preprocessing Inside the Endpoint

The model was trained on tensors produced by a specific transform pipeline: `ToTensor` followed by `Normalize` with the CIFAR-10 channel statistics. The endpoint reproduces that pipeline exactly, in numpy:

1. Decode the uploaded bytes with PIL and convert to RGB, which guarantees three channels even if the client sends grayscale or RGBA.
2. Resize to 32x32, the input size the network was trained on.
3. Divide by 255 to scale pixel values from integers 0-255 to floats 0.0-1.0. This mirrors `ToTensor`.
4. Subtract the per-channel mean and divide by the per-channel standard deviation:

```
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
```

These are the true statistics of the CIFAR-10 training set, the same constants used in training and in the C++ inference stage. The model has only ever seen data normalized this way, so inference input must match.

5. Transpose from HWC (height, width, channel, how PIL and numpy lay images out) to CHW (channel, height, width, what the model expects). Same channels-first convention as the `[3, 32, 32]` tensors in training.
6. Add a batch dimension to make the final shape `[1, 3, 32, 32]`.

Any deviation here fails silently: the server still returns a well-formed response, just with wrong scores. This is why the output is verified against the training-side reference rather than trusted.

## Why the Model Loads Once

The `InferenceSession` is created at module level, when the server process starts, not inside the endpoint. Loading the model means reading the file, parsing the graph, and preparing optimized kernels, which is expensive. Doing it per request would add that cost to every prediction. Loading once and reusing the session across all requests is the standard serving pattern: pay the startup cost once, then every request only pays for its own forward pass.

## Docker Explained

The server runs on a specific stack: a Python version, FastAPI, uvicorn, onnxruntime, numpy, Pillow, all at particular versions. Reproducing that stack by hand on another machine is exactly the kind of tedious, error-prone work that causes it works on my machine failures.

Docker solves this by packaging the application together with its entire environment into an image. The image is built once from a `Dockerfile`, a plain-text recipe. Anyone with Docker can run that image and get a bit-for-bit identical environment, whether on a laptop, a teammate's machine, or a cloud server.

The vocabulary: the `Dockerfile` is the recipe, `docker build` executes the recipe to produce an image, and `docker run` starts a container, which is a running instance of the image, isolated from the host machine.

```
Dockerfile --(docker build)--> Image --(docker run)--> Container
```

This is also what makes the EC2 step trivial. The cloud server does not need Python or any package installed. It needs Docker, the image, and nothing else.

## The Dockerfile Line by Line

```dockerfile
FROM python:3.12-slim
```

Start from an official minimal Python image rather than a full OS. Smaller image, faster builds, less attack surface.

```dockerfile
WORKDIR /app
```

Set the working directory inside the container. All later paths are relative to it.

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```

Copy only the requirements file first and install dependencies. Docker caches each build step in a layer. Because the requirements rarely change, this expensive install layer is reused across rebuilds; editing application code does not trigger a reinstall of every package. `--no-cache-dir` keeps pip's download cache out of the image to keep it small.

```dockerfile
COPY app/ app/
COPY model/ model/
```

Copy the FastAPI application and the ONNX model (both the `.onnx` graph file and the `.onnx.data` external weights file, which must travel together) into the image.

```dockerfile
EXPOSE 8000
```

Documents that the service listens on port 8000. It does not open the port by itself; the `-p` flag at run time does the actual mapping.

```dockerfile
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

The command the container runs at startup. `--host 0.0.0.0` makes uvicorn listen on all network interfaces inside the container. Without it, uvicorn binds to localhost inside the container, which is unreachable from outside; this is the single most common Docker networking mistake.

## EC2 Deployment

EC2 is AWS's rent-a-server service. An instance is a virtual machine with a public IP address, reachable from the internet. The deployment is intentionally simple:

1. Launch an Ubuntu instance (a free-tier t2.micro is sufficient for this model).
2. Configure the security group, which is EC2's firewall: allow SSH on port 22 from your own IP for administration, and allow TCP on port 8000 from anywhere so clients can reach the API.
3. SSH in, install Docker, copy the repository over.
4. `docker build` and `docker run` exactly as on the local machine.

Because the container carries its whole environment, the server behaves identically on EC2 as it did locally. The same curl request against the instance's public IP returns the same scores as it did on localhost. That is the payoff of the Docker step.

## Verification Across the Whole Pipeline

The success criterion for every stage of this project is the same: identical scores on the same test image. The bundled cat image produces this score vector at every stage:

```
[-1.481, -3.036, -9.701, 7.313, -8.940, -0.341, -10.084, -2.854, -2.663, -3.823]
```

Measured at: PyTorch model in Python, ONNX Runtime in Python, ONNX Runtime in native C++, this FastAPI server locally, the server inside Docker, and the server running on EC2. Six execution contexts, one set of numbers, prediction cat in all of them. When any future change breaks the chain, comparing scores against this reference isolates which stage introduced the difference.

## Project Structure

```
cifar10-server/
  README.md
  requirements.txt        python dependencies
  Dockerfile              container build recipe
  .gitignore
  app/
    main.py               FastAPI application: endpoints, preprocessing, inference
  model/
    cifar10_cnn.onnx      exported model graph
    cifar10_cnn.onnx.data exported model weights (external data file)
```

The model files are committed so the repository is self-contained: clone, build, run, with no dependency on the training repository.

## Run Locally

```bash
git clone https://github.com/INKiE1911/cifar10-server.git
cd cifar10-server
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Test:

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@path/to/image.png"
```

Or open `http://localhost:8000/docs` in a browser for the interactive UI.

## Run With Docker

```bash
docker build -t cifar10-server .
docker run -p 8000:8000 cifar10-server
```

`-t cifar10-server` names the image. `-p 8000:8000` maps port 8000 on the host to port 8000 inside the container. The same curl and `/docs` checks apply.

## Deploy to EC2

On a fresh Ubuntu instance with ports 22 and 8000 open:

```bash
sudo apt update && sudo apt install docker.io -y
sudo usermod -aG docker $USER
# reconnect ssh so the group change applies
git clone https://github.com/INKiE1911/cifar10-server.git
cd cifar10-server
docker build -t cifar10-server .
docker run -d -p 8000:8000 cifar10-server
```

`-d` runs the container detached so it keeps serving after the SSH session closes. Then from any machine:

```bash
curl -X POST "http://<ec2-public-ip>:8000/predict" -F "file=@image.png"
```

Note on cost: a t2.micro stays within the AWS free tier, but stop the instance when not in use. A stopped instance costs nothing for compute.

## Configuration

The serving constants live at the top of `app/main.py`:

| Constant    | Value                  | Meaning                                             |
| ----------- | ---------------------- | --------------------------------------------------- |
| NORM_MEAN   | 0.4914, 0.4822, 0.4465 | per-channel normalization mean, must match training |
| NORM_STD    | 0.2470, 0.2435, 0.2616 | per-channel normalization std, must match training  |
| CLASS_NAMES | airplane ... truck     | index-to-label mapping                              |
| model path  | model/cifar10_cnn.onnx | ONNX graph loaded at startup                        |
| input name  | x                      | model input tensor name from the export             |
| port        | 8000                   | uvicorn listen port (also in Dockerfile CMD)        |

Serving a different model comes down to swapping the files in `model/`, updating these constants, and adjusting the preprocessing to whatever that model was trained on.
