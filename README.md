# Human Activity Recognition

EGR 444 final project by **Cyril Burke** and **Damian Lapena Vidal**.

We are using smartphone accelerometer and gyroscope data to recognize six activities: walking, walking upstairs, walking downstairs, sitting, standing, and lying down. We plan to compare a 1D CNN and LSTM and build a webpage to demonstrate activity predictions.

Currently, we are exploring the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) in [Notebooks/EDA.ipynb](Notebooks/EDA.ipynb).

## Setup

Open the project in VS Code with the Python and Jupyter extensions installed. In the PowerShell terminal, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download and extract the dataset linked above. Update `data_dir` in the notebook to the folder containing `train` and `test`, select `.venv` as the notebook kernel, and run the cells in order.

## Project notes

- [Project timeline](PROJECT_TIMELINE.md)
- [Experiment log](experiment_log.md)
- Final deadline: December 10, 2026
