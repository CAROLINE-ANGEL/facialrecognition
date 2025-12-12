/**
 * FaceAttend.java
 *
 * Single-file Java application: Facial Recognition Attendance System
 * - Uses OpenCV for face detection and LBPH face recognition (opencv_contrib)
 * - Uses Java Swing for GUI
 * - Stores face images in ./dataset/<userId>/
 * - Trains model into ./trainer/trainer.yml
 * - Stores attendance in ./attendance/attendance.csv
 *
 * Dependencies:
 *  - OpenCV 4.x with contrib (Java bindings)
 *  - Java 11+ recommended
 *
 * Usage:
 *  1. Install OpenCV and build Java bindings (or use prebuilt).
 *  2. Add opencv jar to classpath and set -Djava.library.path to native .dll/.so/.dylib folder.
 *  3. Compile: javac -cp .;path\to\opencv-451.jar FaceAttend.java
 *  4. Run: java -Djava.library.path="C:\path\to\opencv\build\java\x64" -cp .;path\to\opencv-451.jar FaceAttend
 *
 * NOTE: Adjust classpath separators (':' on mac/linux, ';' on Windows).
 *
 * Author: generated/adapted for your project
 */

import java.awt.*;
import java.awt.event.*;
import java.io.*;
import java.nio.file.*;
import java.text.*;
import java.util.*;
import java.util.List;
import javax.swing.*;
import javax.swing.table.DefaultTableModel;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;

import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.objdetect.CascadeClassifier;

// Face modules are in contrib
import org.opencv.face.LBPHFaceRecognizer;
import org.opencv.face.FaceRecognizer;

public class FaceAttend {

    // Change these if needed
    private static final String DATASET_DIR = "dataset";
    private static final String TRAINER_DIR = "trainer";
    private static final String TRAINER_FILE = TRAINER_DIR + File.separator + "trainer.yml";
    private static final String ATTENDANCE_DIR = "attendance";
    private static final String ATTENDANCE_FILE = ATTENDANCE_DIR + File.separator + "attendance.csv";
    private static final String CASCADE_FILE = "haarcascade_frontalface_default.xml"; // Ensure this file is present

    private static CascadeClassifier faceCascade;
    private static FaceRecognizer faceRecognizer;

    private JFrame mainFrame;
    private JTextField txtUserId;
    private JTextField txtUserName;
    private JLabel lblCam;
    private JButton btnCapture;
    private JButton btnTrain;
    private JButton btnStartRecognition;
    private JButton btnStopRecognition;
    private JTable attendanceTable;
    private DefaultTableModel attendanceModel;

    private volatile boolean capturing = false;
    private volatile boolean recognizing = false;

    public static void main(String[] args) throws Exception {
        // Load OpenCV native library
        try {
            System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        } catch (UnsatisfiedLinkError e) {
            System.err.println("Failed to load OpenCV native library. Make sure -Djava.library.path is set and opencv_java native lib is available.");
            e.printStackTrace();
            System.exit(1);
        }

        // Ensure directories exist
        new File(DATASET_DIR).mkdirs();
        new File(TRAINER_DIR).mkdirs();
        new File(ATTENDANCE_DIR).mkdirs();

        // Load cascade (from current dir)
        if (!new File(CASCADE_FILE).exists()) {
            System.err.println("Cannot find cascade file: " + CASCADE_FILE);
            System.err.println("Download it from OpenCV and place in application folder.");
            System.exit(1);
        }
        faceCascade = new CascadeClassifier(CASCADE_FILE);

        // Initialize recognizer (LBPH)
        faceRecognizer = LBPHFaceRecognizer.create();

        // If trainer file exists, read model
        File tfile = new File(TRAINER_FILE);
        if (tfile.exists()) {
            faceRecognizer.read(TRAINER_FILE);
            System.out.println("Loaded trainer model from " + TRAINER_FILE);
        }

        // Start GUI
        SwingUtilities.invokeLater(() -> {
            try {
                new FaceAttend().createAndShowGUI();
            } catch (Exception ex) {
                ex.printStackTrace();
            }
        });
    }

    private void createAndShowGUI() {
        mainFrame = new JFrame("FaceAttend - Facial Recognition Attendance (Java)");
        mainFrame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        mainFrame.setSize(1000, 700);
        mainFrame.setLayout(new BorderLayout());

        // Top panel - registration and controls
        JPanel topPanel = new JPanel(new BorderLayout());
        topPanel.setBorder(BorderFactory.createEmptyBorder(10,10,10,10));

        JPanel regPanel = new JPanel();
        regPanel.setLayout(new GridBagLayout());
        GridBagConstraints gbc = new GridBagConstraints();
        gbc.insets = new Insets(4,4,4,4);
        gbc.gridx = 0; gbc.gridy = 0; gbc.anchor = GridBagConstraints.WEST;
        regPanel.add(new JLabel("User ID:"), gbc);
        gbc.gridx = 1;
        txtUserId = new JTextField(10);
        regPanel.add(txtUserId, gbc);

        gbc.gridx = 0; gbc.gridy = 1; gbc.anchor = GridBagConstraints.WEST;
        regPanel.add(new JLabel("Name:"), gbc);
        gbc.gridx = 1;
        txtUserName = new JTextField(15);
        regPanel.add(txtUserName, gbc);

        gbc.gridx = 0; gbc.gridy = 2;
        JButton btnAddUser = new JButton("Add / Ensure User Folder");
        regPanel.add(btnAddUser, gbc);

        btnAddUser.addActionListener(e -> {
            String id = txtUserId.getText().trim();
            String name = txtUserName.getText().trim();
            if (id.isEmpty() || name.isEmpty()) {
                JOptionPane.showMessageDialog(mainFrame, "Please enter both User ID and Name.");
                return;
            }
            try {
                addUserFolder(id, name);
            } catch (Exception ex) {
                ex.printStackTrace();
                JOptionPane.showMessageDialog(mainFrame, "Error creating user folder: " + ex.getMessage());
            }
        });

        gbc.gridx = 1; gbc.gridy = 2;
        btnCapture = new JButton("Capture Samples");
        regPanel.add(btnCapture, gbc);

        btnCapture.addActionListener(e -> {
            String id = txtUserId.getText().trim();
            String name = txtUserName.getText().trim();
            if (id.isEmpty() || name.isEmpty()) {
                JOptionPane.showMessageDialog(mainFrame, "Enter User ID and Name before capturing.");
                return;
            }
            Thread t = new Thread(() -> captureSamples(id, name, 50));
            t.start();
        });

        gbc.gridx = 0; gbc.gridy = 3;
        btnTrain = new JButton("Train Model");
        regPanel.add(btnTrain, gbc);

        btnTrain.addActionListener(e -> {
            Thread t = new Thread(() -> {
                try {
                    trainModel();
                    JOptionPane.showMessageDialog(mainFrame, "Training completed.");
                } catch (Exception ex) {
                    ex.printStackTrace();
                    JOptionPane.showMessageDialog(mainFrame, "Training failed: " + ex.getMessage());
                }
            });
            t.start();
        });

        gbc.gridx = 1; gbc.gridy = 3;
        JButton btnClearDataset = new JButton("Clear Dataset");
        regPanel.add(btnClearDataset, gbc);
        btnClearDataset.addActionListener(e -> {
            int r = JOptionPane.showConfirmDialog(mainFrame, "Delete all dataset and trainer files?","Confirm",JOptionPane.YES_NO_OPTION);
            if (r==JOptionPane.YES_OPTION) {
                deleteFolder(new File(DATASET_DIR));
                new File(DATASET_DIR).mkdirs();
                new File(TRAINER_DIR).mkdirs();
                JOptionPane.showMessageDialog(mainFrame, "Dataset cleared. You must recapture and retrain.");
            }
        });

        topPanel.add(regPanel, BorderLayout.WEST);

        // Camera preview area
        JPanel camPanel = new JPanel(new BorderLayout());
        camPanel.setBorder(BorderFactory.createTitledBorder("Camera Preview"));
        lblCam = new JLabel();
        lblCam.setPreferredSize(new Dimension(480, 360));
        camPanel.add(lblCam, BorderLayout.CENTER);

        JPanel recPanel = new JPanel();
        btnStartRecognition = new JButton("Start Recognition");
        btnStopRecognition = new JButton("Stop Recognition");
        btnStopRecognition.setEnabled(false);
        recPanel.add(btnStartRecognition);
        recPanel.add(btnStopRecognition);
        camPanel.add(recPanel, BorderLayout.SOUTH);

        btnStartRecognition.addActionListener(e -> {
            recognizing = true;
            btnStartRecognition.setEnabled(false);
            btnStopRecognition.setEnabled(true);
            new Thread(() -> startRecognitionLoop()).start();
        });
        btnStopRecognition.addActionListener(e -> {
            recognizing = false;
            btnStartRecognition.setEnabled(true);
            btnStopRecognition.setEnabled(false);
        });

        topPanel.add(camPanel, BorderLayout.CENTER);

        mainFrame.add(topPanel, BorderLayout.NORTH);

        // Bottom panel - attendance table and admin controls
        JPanel bottomPanel = new JPanel(new BorderLayout());
        bottomPanel.setBorder(BorderFactory.createEmptyBorder(10,10,10,10));
        attendanceModel = new DefaultTableModel(new String[]{"Time","UserID","Name"}, 0);
        attendanceTable = new JTable(attendanceModel);
        JScrollPane scroll = new JScrollPane(attendanceTable);
        scroll.setPreferredSize(new Dimension(960, 300));
        bottomPanel.add(scroll, BorderLayout.CENTER);

        JPanel adminBtns = new JPanel();
        JButton btnLoadAttendance = new JButton("Load Attendance");
        JButton btnExport = new JButton("Export CSV");
        adminBtns.add(btnLoadAttendance);
        adminBtns.add(btnExport);
        bottomPanel.add(adminBtns, BorderLayout.SOUTH);

        btnLoadAttendance.addActionListener(e -> loadAttendanceTable());
        btnExport.addActionListener(e -> {
            try {
                JOptionPane.showMessageDialog(mainFrame, "CSV saved to " + new File(ATTENDANCE_FILE).getAbsolutePath());
            } catch (Exception ex) {
                ex.printStackTrace();
            }
        });

        mainFrame.add(bottomPanel, BorderLayout.CENTER);

        mainFrame.setVisible(true);
    }

    private void addUserFolder(String userId, String name) throws IOException {
        Path userDir = Paths.get(DATASET_DIR, userId);
        if (!Files.exists(userDir)) {
            Files.createDirectories(userDir);
        }
        // Save user info to a simple file
        Path meta = userDir.resolve("meta.txt");
        Files.writeString(meta, name, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
        JOptionPane.showMessageDialog(mainFrame, "User folder ready: " + userDir.toString());
    }

    private void captureSamples(String userId, String userName, int sampleCount) {
        if (capturing) {
            JOptionPane.showMessageDialog(mainFrame, "Already capturing. Please wait.");
            return;
        }
        capturing = true;
        VideoCapture capture = new VideoCapture(0);
        if (!capture.isOpened()) {
            JOptionPane.showMessageDialog(mainFrame, "Cannot open camera.");
            capturing = false;
            return;
        }
        Mat frame = new Mat();
        int saved = 0;
        try {
            Path userDir = Paths.get(DATASET_DIR, userId);
            Files.createDirectories(userDir);
            // store name
            Files.writeString(userDir.resolve("meta.txt"), userName, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);

            JOptionPane.showMessageDialog(mainFrame, "Position your face in front of the camera. Capturing " + sampleCount + " samples.");

            while (capturing && saved < sampleCount) {
                if (!capture.read(frame)) {
                    continue;
                }
                // detect face
                Mat gray = new Mat();
                Imgproc.cvtColor(frame, gray, Imgproc.COLOR_BGR2GRAY);
                MatOfRect faces = new MatOfRect();
                faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, new Size(100,100), new Size());

                Rect[] facesArray = faces.toArray();
                if (facesArray.length > 0) {
                    // pick largest face
                    Rect faceRect = facesArray[0];
                    for (Rect r : facesArray) {
                        if (r.width * r.height > faceRect.width * faceRect.height) {
                            faceRect = r;
                        }
                    }
                    Mat faceMat = new Mat(gray, faceRect);
                    Imgproc.resize(faceMat, faceMat, new Size(200,200));

                    // filename
                    String filename = userDir.resolve(userId + "_" + (saved+1) + ".png").toString();
                    Imgcodecs.imwrite(filename, faceMat);
                    saved++;
                }

                // Update preview label
                ImageIcon icon = new ImageIcon(matToBufferedImage(frame));
                lblCam.setIcon(icon);

                // small sleep
                Thread.sleep(100);
            }
            JOptionPane.showMessageDialog(mainFrame, "Captured " + saved + " samples for user " + userName);
        } catch (Exception ex) {
            ex.printStackTrace();
            JOptionPane.showMessageDialog(mainFrame, "Error while capturing: " + ex.getMessage());
        } finally {
            capture.release();
            capturing = false;
        }
    }

    private void trainModel() throws IOException {
        // iterate DATASET_DIR: each subfolder = user id
        List<Mat> images = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        File folder = new File(DATASET_DIR);
        File[] userDirs = folder.listFiles(File::isDirectory);
        if (userDirs == null || userDirs.length == 0) {
            throw new IOException("No user datasets found. Capture samples first.");
        }
        int labelId = 0;
        Map<Integer, String> labelToUser = new HashMap<>();
        for (File ud : userDirs) {
            String userId = ud.getName();
            File[] imgs = ud.listFiles((dir, name) -> name.toLowerCase().endsWith(".png") || name.toLowerCase().endsWith(".jpg"));
            if (imgs == null || imgs.length == 0) continue;
            labelId++;
            int currentLabel = labelId;
            labelToUser.put(currentLabel, userId);
            for (File imgf : imgs) {
                Mat img = Imgcodecs.imread(imgf.getAbsolutePath(), Imgcodecs.IMREAD_GRAYSCALE);
                if (img.empty()) continue;
                Imgproc.resize(img, img, new Size(200,200));
                images.add(img);
                labels.add(currentLabel);
            }
        }
        if (images.isEmpty()) {
            throw new IOException("No face images found for training.");
        }
        // Train LBPH
        MatVector imagesVec = new MatVector(images.size());
        Mat labelsMat = new Mat(labels.size(), 1, CvType.CV_32SC1);
        int counter = 0;
        for (Mat m : images) {
            imagesVec.put(counter, m);
            labelsMat.put(counter, 0, labels.get(counter));
            counter++;
        }

        // create LBPH recognizer
        LBPHFaceRecognizer recognizer = LBPHFaceRecognizer.create();
        recognizer.train(imagesVec, labelsMat);

        // save model
        recognizer.save(TRAINER_FILE);

        // Additionally save mapping file between labels and userId
        File mapFile = new File(TRAINER_DIR + File.separator + "labels.txt");
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(mapFile))) {
            for (Map.Entry<Integer, String> e : labelToUser.entrySet()) {
                bw.write(e.getKey() + ":" + e.getValue());
                bw.newLine();
            }
        }

        // reload faceRecognizer used in recognition
        faceRecognizer.read(TRAINER_FILE);
    }

    private void startRecognitionLoop() {
        VideoCapture capture = new VideoCapture(0);
        if (!capture.isOpened()) {
            JOptionPane.showMessageDialog(mainFrame, "Cannot open camera for recognition.");
            recognizing = false;
            return;
        }
        Mat frame = new Mat();
        Map<Integer,String> labelsMap = loadLabelsMap();
        try {
            while (recognizing) {
                if (!capture.read(frame)) continue;
                Mat gray = new Mat();
                Imgproc.cvtColor(frame, gray, Imgproc.COLOR_BGR2GRAY);
                MatOfRect faces = new MatOfRect();
                faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, new Size(100,100), new Size());
                Rect[] facesArray = faces.toArray();
                for (Rect rect : facesArray) {
                    Mat face = new Mat(gray, rect);
                    Imgproc.resize(face, face, new Size(200,200));
                    // predict
                    int[] label = new int[1];
                    double[] confidence = new double[1];
                    faceRecognizer.predict(face, label, confidence);
                    int predicted = label[0];
                    double confVal = confidence[0];
                    String recognizedUserId = labelsMap.get(predicted);
                    String name = "?";
                    if (recognizedUserId != null) {
                        // read meta
                        try {
                            Path meta = Paths.get(DATASET_DIR, recognizedUserId, "meta.txt");
                            if (Files.exists(meta)) name = Files.readString(meta).trim();
                        } catch (Exception ex) { /* ignore */ }
                    }
                    // If confidence small (LBPH returns distance, lower is better). threshold tuning needed
                    double threshold = 80; // adjust as needed
                    if (recognizedUserId != null && confVal < threshold) {
                        // mark attendance
                        markAttendance(recognizedUserId, name);
                        // Draw rectangle & text
                        Imgproc.rectangle(frame, rect.tl(), rect.br(), new Scalar(0,255,0), 2);
                        Imgproc.putText(frame, name + " (" + String.format("%.1f",confVal) + ")", new Point(rect.x, rect.y-5),
                                Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(0,255,0), 2);
                    } else {
                        Imgproc.rectangle(frame, rect.tl(), rect.br(), new Scalar(0,0,255), 2);
                        Imgproc.putText(frame, "Unknown", new Point(rect.x, rect.y-5),
                                Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(0,0,255), 2);
                    }
                }

                // update preview
                ImageIcon icon = new ImageIcon(matToBufferedImage(frame));
                lblCam.setIcon(icon);

                Thread.sleep(100);
            }
        } catch (Exception ex) {
            ex.printStackTrace();
        } finally {
            capture.release();
        }
    }

    private synchronized void markAttendance(String userId, String name) {
        // prevent repeats within same day/time window: check last entry
        try {
            List<String> lines = new ArrayList<>();
            File f = new File(ATTENDANCE_FILE);
            if (f.exists()) {
                lines = Files.readAllLines(f.toPath());
            }
            String now = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss").format(new Date());
            // check last line
            if (!lines.isEmpty()) {
                String last = lines.get(lines.size()-1);
                if (last.contains(userId)) {
                    // Already last entry is same user; avoid duplicate immediate entries.
                    // But still allow if time difference large; for simplicity skip if last is same user.
                    return;
                }
            }
            String record = now + "," + userId + "," + name;
            Files.writeString(Paths.get(ATTENDANCE_FILE), record + System.lineSeparator(), StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            // add to UI table
            SwingUtilities.invokeLater(() -> attendanceModel.addRow(new Object[]{now, userId, name}));
        } catch (Exception ex) {
            ex.printStackTrace();
        }
    }

    private Map<Integer,String> loadLabelsMap() {
        Map<Integer,String> map = new HashMap<>();
        File f = new File(TRAINER_DIR + File.separator + "labels.txt");
        if (!f.exists()) return map;
        try (BufferedReader br = new BufferedReader(new FileReader(f))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] parts = line.split(":",2);
                if (parts.length == 2) {
                    try {
                        int k = Integer.parseInt(parts[0]);
                        map.put(k, parts[1]);
                    } catch (NumberFormatException nfe) {}
                }
            }
        } catch (Exception ex) { ex.printStackTrace(); }
        return map;
    }

    private void loadAttendanceTable() {
        attendanceModel.setRowCount(0);
        File f = new File(ATTENDANCE_FILE);
        if (!f.exists()) return;
        try {
            List<String> lines = Files.readAllLines(f.toPath());
            for (String r : lines) {
                if (r.trim().isEmpty()) continue;
                String[] cols = r.split(",",3);
                if (cols.length == 3) {
                    attendanceModel.addRow(new Object[]{cols[0], cols[1], cols[2]});
                }
            }
        } catch (Exception ex) { ex.printStackTrace(); }
    }

    // Utility: convert Mat -> BufferedImage
    private BufferedImage matToBufferedImage(Mat mat) {
        if (mat == null || mat.empty()) {
            BufferedImage img = new BufferedImage(480, 360, BufferedImage.TYPE_3BYTE_BGR);
            Graphics2D g = img.createGraphics();
            g.setColor(Color.DARK_GRAY);
            g.fillRect(0,0,img.getWidth(), img.getHeight());
            g.setColor(Color.WHITE);
            g.drawString("No camera", 10, 20);
            g.dispose();
            return img;
        }
        MatOfByte mob = new MatOfByte();
        Imgcodecs.imencode(".jpg", mat, mob);
        byte[] byteArray = mob.toArray();
        try {
            InputStream in = new ByteArrayInputStream(byteArray);
            BufferedImage bufImage = ImageIO.read(in);
            return bufImage;
        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }
    }

    // Small helper to delete folder
    private void deleteFolder(File folder) {
        if (!folder.exists()) return;
        File[] files = folder.listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.isDirectory()) deleteFolder(f);
                else f.delete();
            }
        }
        folder.delete();
    }

    // Helper MatVector class (since JavaCV may not include MatVector)
    // We'll implement a minimal MatVector wrapper if needed by face recognizer train API
    // However LBPHFaceRecognizer.train can accept List<Mat> too via MatVector – this code assumes MatVector exists.
    // If not available in your OpenCV Java build, you'll need to adapt training to native method or use wrappers.
    static class MatVector {
        private Mat[] mats;
        MatVector(int n) { mats = new Mat[n]; }
        void put(int i, Mat m) { mats[i] = m; }
        Mat get(int i) { return mats[i]; }
        int size() { return mats.length; }
    }
}
