# **Monday**, 11/9/2026

### *Cyril*
1. Set up the .venv and .gitignore so we have full reproducability.
2. Started EDA. Imported all files into data frames and generated some simple graphs for each channel showing CHANNEL_INPUT vs. TIME. Took note of any interesting findings and relationships that I found at the bottom.
3. Duplicated and began tailoring the src/ scripts from our ocean-forecasting project to this one



# **Wednesday**, 11/25/2026

### *Cyril*
1. Finished up EDA exploring relationships between variance in data channels and channel means.
    - Found that laying down should be the easiest to classify based of its x-axis data alone.
    - More generally, stationary activities are very easy to distiguish from moving activities
2. Began tuning of small cnn


# **Friday**, 11/27 /2026

### *Cyril*
1. Added 1 level of data augmentation (random flips and swaps)
    - Filpped y and z axis data and reversed it (multiply by -1) for all acceleration and gyroscopic channels
    - X-axis remains untouched because it is the vertical axis
    - These changes are to add some variety as if people were walking in different directions instead of the one direction when testing
    - Also emulates the sensors(mounted phone) being in different orientations

  # **Saturday**, 11/28/2026

### *Cyril*
1. Added 1 level of data augmentation (random flips and swaps)
    - Filpped y and z axis data and reversed it (multiply by -1) for all acceleration and gyroscopic channels
    - X-axis remains untouched because it is the vertical axis
    - These changes are to add some variety as if people were walking in different directions instead of the one direction when testing
    - Also emulates the sensors(mounted phone) being in different orientations