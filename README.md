# Cluster Face
## Sorting Images by Face via Face Clustering

### Description
Cluster Face is a program that sorts images based on the faces found within them. It categorises images by clustering extracted face embeddings using Affinity Propagation (or DBSCAN in the enhanced version) and automatically assigns identities based on historical data.

### What does it do?
**Version 1.1.0**

***New Features:*** *Added confidence heuristic*

The main thing the Cluster Face does is it sorts the images by the faces contained in it.

### How to download?
First create a virtual environment in your preferred location and access it. Run the following command to download the packages in the requirements.txt

``` pip install -r requirements.txt ```

### Usage
Place your images inside the input directory and then run `python main.py` in the terminal to sort the images into the output directory.

Make sure it to clear everything in the output folder beforehand as it might replace old images that have the same filename as the new ones.

### Preview

### How it works?
![Flowchart](./resources/flowchart.drawio.svg)

The program follows the flowchart above.

The main idea of this program is to associate an image with a feature vector or a vector representation of the image (or part of it). The feature vector of our image is the embeddings of the main face. Embeddings are like signatures, they are used to discern or find the similarities of the images based on the distances they have on other embeddings. We then cluster these feature vectors, to see which embeddings are close to one another. Based on the found clusters of feature vectors, we then rearrange the images in the input directory to the output directory, essentially sorting it.

### Decisions
(1) Face Detection:<br>For this project, a DNN-based approach was used instead of Haar-Cascade to ensure each face has a confidence value, which helps in identifying a 'representative face' for each image. In group shots, the representative face is the one most visible and clear. The model used is YuNet, chosen for its high performance and ability to detect faces even with masks.

(2) Clustering Algorithm:<br>Affinity Propagation (AP) was chosen for its ability to cluster data without requiring a predefined number of clusters. AP's use of exemplars also allows for identifying faces across different runs, enabling images to be sorted by consistent person identities.

### Known Issues:
(1) There is no guarantee that exemplars from an old iteration will not merge into a single cluster in the next iteration. Similarly, new exemplars in a current iteration might merge in subsequent runs.

---
