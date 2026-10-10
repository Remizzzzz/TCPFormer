#produce the 2D keypoints from the video, keeping the confidence score of each keypoint:
#TCPFormer takes (x, y, confidence) as input, while the STCFormer demo computes the
#confidence but does not save it;

#2 : convert them to the input format expected by the model (from COCO to Human3.6M keypoint
#format);

#3 : build the model and load the pretrained weights;

#4 : run the model on the sequence of frames

#5 : handle the output of the model.