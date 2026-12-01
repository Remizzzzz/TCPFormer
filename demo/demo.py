#produce the 2D keypoints from the video, keeping the confidence score of each keypoint:
#TCPFormer takes (x, y, confidence) as input, while the STCFormer demo computes the
#confidence but does not save it;

#2 : convert them to the input format expected by the model (from COCO to Human3.6M keypoint
#format);

#3 : build the model and load the pretrained weights;

#4 : run the model on the sequence of frames

#5 : handle the output of the model.

import sys, os, argparse, copy, glob
import cv2, numpy as np, torch
from tqdm import tqdm
sys.path.append(os.getcwd())                       # pour `utils` et `model`
from lib.preprocess import h36m_coco_format, revise_kpts
from lib.hrnet.gen_kpts import gen_video_kpts as hrnet_pose
from utils.tools import get_config
from utils.learning import load_model_TCPFormer
from utils.data import flip_data

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

plt.switch_backend('agg')                          # headless: figures are only saved to disk

# TCPFormer outputs are about half the scale of STCFormer's (metres): the 3D box in
# show3Dpose is sized for metres, so the display is multiplied by this factor.
# Only used for drawing; the saved .npz keeps the raw model output.
DISPLAY_SCALE = 2.0


def camera_to_world(X, R, t=0):
    """Rotate (17, 3) points by quaternion R = (w, x, y, z), then translate by t."""
    q = np.tile(R, (*X.shape[:-1], 1))
    qvec = q[..., 1:]
    uv = np.cross(qvec, X)
    uuv = np.cross(qvec, uv)
    return X + 2 * (q[..., :1] * uv + uuv) + t


def show2Dpose(kps, img):
    """Draw the 2D skeleton (H36M format, 17 joints) on `img`. kps: (17, 2) pixels."""
    connections = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5],
                   [5, 6], [0, 7], [7, 8], [8, 9], [9, 10],
                   [8, 11], [11, 12], [12, 13], [8, 14], [14, 15], [15, 16]]
    LR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)
    lcolor, rcolor, thickness = (255, 0, 0), (0, 0, 255), 3

    for j, c in enumerate(connections):
        start = list(map(int, kps[c[0]]))
        end = list(map(int, kps[c[1]]))
        cv2.line(img, (start[0], start[1]), (end[0], end[1]), lcolor if LR[j] else rcolor, thickness)
        cv2.circle(img, (start[0], start[1]), thickness=-1, color=(0, 255, 0), radius=3)
        cv2.circle(img, (end[0], end[1]), thickness=-1, color=(0, 255, 0), radius=3)
    return img


def show3Dpose(vals, ax):
    """Plot the 3D skeleton `vals` (17, 3) on the matplotlib 3D axis `ax`."""
    ax.view_init(elev=15., azim=70)
    lcolor, rcolor = (0, 0, 1), (1, 0, 0)

    I = np.array([0, 0, 1, 4, 2, 5, 0, 7, 8, 8, 14, 15, 11, 12, 8, 9])
    J = np.array([1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10])
    LR = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], dtype=bool)

    for i in np.arange(len(I)):
        x, y, z = [np.array([vals[I[i], j], vals[J[i], j]]) for j in range(3)]
        ax.plot(x, y, z, lw=2, color=lcolor if LR[i] else rcolor)

    RADIUS, RADIUS_Z = 0.72, 0.7
    xroot, yroot, zroot = vals[0, 0], vals[0, 1], vals[0, 2]
    ax.set_xlim3d([-RADIUS + xroot, RADIUS + xroot])
    ax.set_ylim3d([-RADIUS + yroot, RADIUS + yroot])
    ax.set_zlim3d([-RADIUS_Z + zroot, RADIUS_Z + zroot])
    ax.set_aspect('equal')

    white = (1.0, 1.0, 1.0, 0.0)
    ax.xaxis.set_pane_color(white)
    ax.yaxis.set_pane_color(white)
    ax.zaxis.set_pane_color(white)
    ax.tick_params('x', labelbottom=False)
    ax.tick_params('y', labelleft=False)
    ax.tick_params('z', labelleft=False)


def showimage(ax, img):
    """Show `img` on axis `ax` without ticks or frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    plt.axis('off')
    ax.imshow(img)


def get_pose2D(video_path,output_dir):
    print('\nGenerating 2D pose...')
    with torch.no_grad():
        kpts, scores = hrnet_pose(video_path, det_dim=416, num_peroson=1, gen_output=True)
    kpts, scores, valid = h36m_coco_format(kpts, scores)   # (1,T,17,2), (1,T,17)
    kpts = revise_kpts(kpts, scores, valid)
    print(f"\n[DEBUG] Number of frames : {len(kpts[0])}") #debug number of frames
    print('Generated 2D pose successfully!')

    #normalisation
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    xy = kpts / w * 2 - np.array([1, h / w])               # même formule que le dataset
    col = scores[..., None]                          # (T, 17) -> (T, 17, 1)
    results = np.concatenate([xy,col], axis=-1).astype(np.float32)        # (1, T, 17, 3)

    output_dir += 'input_2D/'
    os.makedirs(output_dir, exist_ok=True)

    # Save the 2D keypoints, read back later by get_pose3D
    output_npz = output_dir + 'keypoints.npz'
    np.savez_compressed(output_npz, reconstruction=results)

    return kpts[0], scores[0]                              # (T,17,2), (T,17)



def get_pose3D(video_path, output_dir, config_path, ckpt_path):
    ## input
    # 2D keypoints produced by get_pose2D: normalised (x, y, conf)
    results = np.load(output_dir + 'input_2D/keypoints.npz', allow_pickle=True)['reconstruction']
    inp = results[0].astype(np.float32)                    # (N, 17, 3)
    N = len(inp)

    cap = cv2.VideoCapture(video_path)
    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if N != video_length:
        print(f'[WARNING] {N} frames of 2D keypoints for {video_length} video frames')

    ## 3 : build the model and load the pretrained weights
    args = get_config(config_path)
    model = load_model_TCPFormer(args).cuda()
    ckpt = torch.load(ckpt_path, map_location='cpu')
    # the checkpoint was saved from nn.DataParallel: keys start with "module."
    state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in ckpt['model'].items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    ## 4 : run the model on clips of T frames (T must match the checkpoint)
    T = args.n_frames
    n_clips = -(-N // T)                                   # ceil(N / T)
    pad = n_clips * T - N
    x = np.pad(inp, ((0, pad), (0, 0), (0, 0)), 'edge') if pad else inp
    x = torch.from_numpy(x).view(n_clips, T, 17, 3).cuda()

    print('\nGenerating 3D pose...')
    outs = []
    with torch.no_grad():
        for b in tqdm(range(n_clips)):
            xb = x[b:b + 1]                                # (1, T, 17, 3)
            y = (model(xb) + flip_data(model(flip_data(xb)))) / 2   # flip test-time augmentation
            y[:, :, 0, :] = 0                              # root-relative: pelvis at the origin
            outs.append(y[0].cpu().numpy())
    pose3d = np.concatenate(outs)[:N]                      # (N, 17, 3), padding removed

    ## 5 : handle the output of the model
    os.makedirs(output_dir + 'output_3D/', exist_ok=True)
    np.savez_compressed(output_dir + 'output_3D/output_keypoints_3d.npz', reconstruction=pose3d)
    print('Generating 3D pose successfully!')

    # Back to pixel coordinates to draw the 2D skeleton on the frames
    kpts_px = (inp[:, :, :2] + np.array([1, h / w])) * w / 2

    rot = np.array([0.1407056450843811, -0.1500701755285263, -0.755240797996521, 0.6223280429840088],
                   dtype='float32')                        # camera -> world quaternion (display only)
    output_dir_2D = output_dir + 'pose2D/'
    output_dir_3D = output_dir + 'pose3D/'
    os.makedirs(output_dir_2D, exist_ok=True)
    os.makedirs(output_dir_3D, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    for i in tqdm(range(N)):
        ret, img = cap.read()
        if not ret:
            break

        ## 2D
        image = show2Dpose(kpts_px[i], copy.deepcopy(img))
        cv2.imwrite(output_dir_2D + '%04d_2D.png' % i, image)

        ## 3D
        post_out = camera_to_world(pose3d[i] * DISPLAY_SCALE, rot, 0)
        post_out[:, 2] -= np.min(post_out[:, 2])           # put the pose on the ground
        fig = plt.figure(figsize=(9.6, 5.4))
        gs = gridspec.GridSpec(1, 1)
        gs.update(wspace=-0.00, hspace=0.05)
        ax = plt.subplot(gs[0], projection='3d')
        show3Dpose(post_out, ax)
        plt.savefig(output_dir_3D + '%04d_3D.png' % i, dpi=200, format='png', bbox_inches='tight')
        plt.close(fig)
    cap.release()

    ## all : 2D image (left) + 3D rendering (right)
    image_2d_dir = sorted(glob.glob(os.path.join(output_dir_2D, '*.png')))
    image_3d_dir = sorted(glob.glob(os.path.join(output_dir_3D, '*.png')))
    output_dir_pose = output_dir + 'pose/'
    os.makedirs(output_dir_pose, exist_ok=True)

    print('\nGenerating demo...')
    for i in tqdm(range(len(image_2d_dir))):
        image_2d = plt.imread(image_2d_dir[i])
        image_3d = plt.imread(image_3d_dir[i])

        edge = (image_2d.shape[1] - image_2d.shape[0]) // 2    # centered square crop
        image_2d = image_2d[:, edge:image_2d.shape[1] - edge]
        edge = 102                                             # remove white margins
        image_3d = image_3d[edge:image_3d.shape[0] - edge, edge:image_3d.shape[1] - edge]

        fig = plt.figure(figsize=(9.6, 5.4))
        ax = plt.subplot(121)
        showimage(ax, image_2d)
        ax.set_title("Input", fontsize=12)
        ax = plt.subplot(122)
        showimage(ax, image_3d)
        ax.set_title("Reconstruction", fontsize=12)
        plt.savefig(output_dir_pose + '%04d_pose.png' % i, dpi=200, bbox_inches='tight')
        plt.close(fig)


def img2video(video_path, output_dir, video_name):
    """Stitch the combined images (pose/ folder) into an .mp4 video."""
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) + 5               # +5 to compensate for rendering time
    cap.release()

    names = sorted(glob.glob(os.path.join(output_dir + 'pose/', '*.png')))
    img = cv2.imread(names[0])
    size = (img.shape[1], img.shape[0])

    videoWrite = cv2.VideoWriter(output_dir + video_name + '.mp4', cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for name in names:
        videoWrite.write(cv2.imread(name))
    videoWrite.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, default='sample_video.mp4', help='input video (in demo/video/)')
    parser.add_argument('--config', type=str, default='configs/h36m/TCPFormer_h36m_81.yaml')
    parser.add_argument('--checkpoint', type=str, default='checkpoint/TCPFormer_h36m_81_405.pth.tr')
    parser.add_argument('--gpu', type=str, default='0')
    opts = parser.parse_args()

    # must be set before PyTorch initialises the GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu

    video_path = './demo/video/' + opts.video
    video_name = video_path.split('/')[-1].split('.')[0]
    output_dir = './demo/output/' + video_name + '/'

    get_pose2D(video_path, output_dir)                                      # 1-2. 2D keypoints + confidence
    get_pose3D(video_path, output_dir, opts.config, opts.checkpoint)        # 3-5. 3D + images
    img2video(video_path, output_dir, video_name)                           # final video
    print('Generating demo successful!')
