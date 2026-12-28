# traffic-analysis

Counts vehicles in a fixed-camera video by type, direction and colour. A small learning project.

![Vehicles with boxes, traces and a live counter](docs/demo.gif)

YOLO26n detects cars, motorcycles, buses and trucks, and ByteTrack tracks them. Each tracked
vehicle is counted once when it crosses a line. The colour is estimated with OpenCV.

## Install and run

You need Python 3.12 or newer. A GPU is optional.

```sh
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first run downloads the sample video and the model. The annotated video, `vehicles.csv` and
the charts are saved in `output/`. Settings are in `config.yaml`. For another video, set the
counting line again. Run the tests with `python -m pytest`.

## Results on the sample video

The system counted 10 vehicles in 21.5 seconds: 8 cars and 2 trucks, 3 going away and 7 incoming.

<img src="docs/vehicles_over_time.png" width="32%" alt="Vehicles over time"> <img src="docs/types.png" width="32%" alt="Vehicles by type"> <img src="docs/colors.png" width="32%" alt="Vehicles by color">

A manual count also gave 10 vehicles. Type, direction and colour were not checked by hand. To check
type and direction, fill in `manual_count.csv` and run `python evaluate.py`.

## Credits and license

- [Ultralytics](https://github.com/ultralytics/ultralytics) and the
  [YOLO26n](https://docs.ultralytics.com/models/yolo26/) model: AGPL-3.0
- [supervision](https://github.com/roboflow/supervision): MIT,
  [OpenCV](https://opencv.org/): Apache-2.0, [Matplotlib](https://matplotlib.org/): its own license
- Video: `vehicles.mp4` from [supervision assets](https://supervision.roboflow.com/latest/assets/).
  Its author and license could not be confirmed, so check them before reusing the video or the GIF.

The code is licensed under [AGPL-3.0](LICENSE).
