import kagglehub

path = kagglehub.dataset_download(
    "shaem97/robovox-sp-cup-2024"
)

print("Dataset downloaded:", path)
