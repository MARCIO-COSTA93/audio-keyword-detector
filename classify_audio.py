"""
Audio Keyword Detector
Implements audio event classification using YAMNet (MobileNetV1-based CNN)
via TensorFlow Hub with sliding window analysis.

Author: Marcio da Costa Oliveira
"""

import argparse
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from pathlib import Path


class AudioClassifier:
    """Audio event classifier using pre-trained YAMNet model."""
    
    def __init__(self, model_url='https://tfhub.dev/google/yamnet/1'):
        """
        Initialize the classifier with YAMNet model.
        
        Args:
            model_url: TensorFlow Hub URL for YAMNet model
        """
        print("Loading YAMNet model from TensorFlow Hub...")
        self.model = hub.load(model_url)
        self.class_names = self._load_class_names()
        print(f"Model loaded successfully! Ready to classify {len(self.class_names)} audio events.")
    
    def _load_class_names(self):
        """Load class names from YAMNet model."""
        class_map_path = self.model.class_map_path().numpy()
        class_names = []
        
        with tf.io.gfile.GFile(class_map_path) as f:
            import csv
            reader = csv.DictReader(f)
            for row in reader:
                class_names.append(row['display_name'])
        
        return class_names
    
    def preprocess_audio(self, audio_path, target_sr=16000):
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            target_sr: Target sample rate (YAMNet expects 16kHz)
            
        Returns:
            Preprocessed audio waveform
        """
        print(f"\nLoading audio: {audio_path}")
        
        # Load audio with librosa (auto-converts to mono and resamples)
        waveform, sample_rate = librosa.load(audio_path, sr=target_sr, mono=True)
        
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Duration: {len(waveform) / sample_rate:.2f} seconds")
        print(f"Total samples: {len(waveform)}")
        
        return waveform, sample_rate
    
    def classify(self, waveform, top_n=10):
        """
        Classify audio using YAMNet model.
        
        Args:
            waveform: Audio waveform (16kHz mono)
            top_n: Number of top predictions to return
            
        Returns:
            List of (class_name, confidence) tuples
        """
        print("\nRunning inference with YAMNet...")
        
        # YAMNet expects float32 input
        waveform = waveform.astype(np.float32)
        
        # Run inference
        # Returns: scores (N_frames, 521), embeddings (N_frames, 1024), spectrogram
        scores, embeddings, spectrogram = self.model(waveform)
        
        # Average scores across all time windows
        mean_scores = np.mean(scores.numpy(), axis=0)
        
        # Get top-N predictions
        top_indices = np.argsort(mean_scores)[::-1][:top_n]
        
        predictions = [
            (self.class_names[idx], float(mean_scores[idx]))
            for idx in top_indices
        ]
        
        return predictions, spectrogram.numpy()
    
    def visualize_results(self, waveform, spectrogram, predictions, sample_rate):
        """
        Visualize audio waveform, spectrogram, and predictions.
        
        Args:
            waveform: Audio waveform
            spectrogram: Mel spectrogram from YAMNet
            predictions: List of (class_name, confidence) tuples
            sample_rate: Audio sample rate
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # Plot waveform
        time_axis = np.arange(len(waveform)) / sample_rate
        axes[0].plot(time_axis, waveform, linewidth=0.5)
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude')
        axes[0].set_title('Audio Waveform')
        axes[0].grid(True, alpha=0.3)
        
        # Plot spectrogram
        axes[1].imshow(spectrogram.T, aspect='auto', origin='lower', 
                      cmap='viridis', interpolation='nearest')
        axes[1].set_xlabel('Time Windows')
        axes[1].set_ylabel('Mel Frequency Bins')
        axes[1].set_title('YAMNet Mel Spectrogram (96 bins)')
        
        # Plot top predictions
        classes = [p[0] for p in predictions[:10]]
        confidences = [p[1] for p in predictions[:10]]
        
        y_pos = np.arange(len(classes))
        axes[2].barh(y_pos, confidences, color='steelblue')
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(classes, fontsize=9)
        axes[2].set_xlabel('Confidence Score')
        axes[2].set_title('Top 10 Audio Event Predictions')
        axes[2].grid(True, alpha=0.3, axis='x')
        axes[2].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('classification_results.png', dpi=150, bbox_inches='tight')
        print("\nVisualization saved as 'classification_results.png'")
        plt.show()


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Audio Keyword Detector using YAMNet',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python classify_audio.py --audio sample.wav
  python classify_audio.py --audio recording.ogg --top 15
        """
    )
    
    parser.add_argument('--audio', type=str, required=True,
                       help='Path to audio file (WAV, OGG, MP3, etc.)')
    parser.add_argument('--top', type=int, default=10,
                       help='Number of top predictions to show (default: 10)')
    parser.add_argument('--no-viz', action='store_true',
                       help='Skip visualization')
    
    args = parser.parse_args()
    
    # Validate audio file exists
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    # Initialize classifier
    classifier = AudioClassifier()
    
    # Preprocess audio
    waveform, sample_rate = classifier.preprocess_audio(str(audio_path))
    
    # Classify
    predictions, spectrogram = classifier.classify(waveform, top_n=args.top)
    
    # Display results
    print(f"\n{'='*60}")
    print(f"TOP {args.top} AUDIO EVENT PREDICTIONS:")
    print(f"{'='*60}")
    
    for i, (class_name, confidence) in enumerate(predictions, 1):
        print(f"{i:2d}. {class_name:30s} {confidence:.4f} ({confidence*100:.2f}%)")
    
    print(f"{'='*60}\n")
    
    # Main prediction
    main_class, main_confidence = predictions[0]
    print(f"🎯 Main detected event: {main_class.upper()} (confidence: {main_confidence:.2%})")
    
    # Visualize
    if not args.no_viz:
        classifier.visualize_results(waveform, spectrogram, predictions, sample_rate)


if __name__ == '__main__':
    main()