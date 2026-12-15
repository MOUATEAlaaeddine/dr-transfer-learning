# Deploy the RetinaLens class demo

The portable demo runs the three MobileNetV4 training strategies and the Scratch CNN on CPU. It includes validation comparisons and diagnostics from all verified runs available at staging time. The full local app can also use the larger checkpoints.

## Build and run

1. From the project root, stage a fresh deployment directory.

   ```sh
   python3 scripts/stage_demo.py output/retinalens-deploy
   cd output/retinalens-deploy
   ```

   If you received the staged directory, open it and start with step 2.

2. On an authorized machine with Docker, build and run the demo.

   ```sh
   docker build -t retinalens-demo .
   docker run --name retinalens-demo --rm -p 127.0.0.1:7860:7860 retinalens-demo
   ```

3. Open [RetinaLens](http://127.0.0.1:7860/). Use **Load example fundus photo** if available, or upload an original colour fundus photo you have permission to use. Try **Analyze an image**, **Compare models → Same photo**, and **Compare models → Frozen test**. An ordinary photo or screenshot should lead to a rejection message with no grades.

For a remote class demo, deploy the same container on an approved server. Keep port 7860 private and put an authenticated HTTPS proxy in front of it, or use SSH forwarding.

```sh
ssh -N -L 7860:127.0.0.1:7860 USER@SERVER
```

The staging script includes the four inference checkpoints, summary metrics and aggregate figures. Raw APTOS images, per-image predictions, training checkpoints and team archives stay on the source machine. The [APTOS competition rules](https://www.kaggle.com/c/aptos2019-blindness-detection/rules) govern access to the dataset. Use only authorized demonstration images. The application is for educational research.

The fundus input check estimates whether an upload resembles a supported capture. RetinaLens may decline to grade genuine captures from another camera or with substantial cropping or distortion.

The optional sample is Mikael Häggström's CC0 right-eye fundus photograph. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_right_eye.jpg)

For the full local deployment, use `python scripts/stage_demo.py output/retinalens-deploy-full --full --link-weights` on the same volume as the original checkpoints. Hard links avoid a second disk copy. Inference includes all five model families and all trained configurations for which verified checkpoints are present. Missing strategies remain labelled when a configuration has no inference checkpoint. Keep the staged directory and original checkpoints local.

## Temporary Gradio share

Run from the repository root with one command and a fresh session directory.

```sh
# Require a login
caffeinate -i python deploy/share_demo.py output/retinalens-deploy-full outputs/share-protected

# Open the app directly from the link
caffeinate -i python deploy/share_demo.py output/retinalens-deploy-full outputs/share-open --no-auth
```

In the default mode, the username is `professor` and the session directory holds the generated password in a private file. With `--no-auth`, anyone with the link can use the demo and submit uploads. Share it with the intended audience and use only de-identified fundus photos. The open link hides Gradio's API footer and removes endpoints from its API listing. Gradio's HTTP queue remains reachable to run the demo.

Press Ctrl-C in the launch terminal to stop sharing, or send SIGINT to the launcher process. The temporary link also expires on its own. The Mac must stay awake and online while sharing.
