import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications.efficientnet import preprocess_input


# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class DeepfakeDetector:
    def __init__(self, img_size=224, batch_size=16):
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        
    def create_model(self):
        """Create model using EfficientNetB0 with transfer learning"""
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size, self.img_size, 3)
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Create model
        inputs = layers.Input(shape=(self.img_size, self.img_size, 3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

       
        
        self.model = models.Model(inputs, outputs)
        
        # Compile model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), 
                    tf.keras.metrics.Recall(), tf.keras.metrics.AUC()]
        )
        
        return self.model
    
    def unfreeze_model(self, num_layers=50):
        """Unfreeze top layers for fine-tuning"""
        base_model = self.model.layers[1]
        base_model.trainable = True
        
        # Freeze all layers except the last num_layers
        for layer in base_model.layers[:-num_layers]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), 
                    tf.keras.metrics.Recall(), tf.keras.metrics.AUC()]
        )
    def prepare_data_generators(self, train_dir, val_dir):
      train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
      )

      val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
      )

      train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(self.img_size, self.img_size),
        batch_size=self.batch_size,
        class_mode='binary',
        shuffle=True
      )

      val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(self.img_size, self.img_size),
        batch_size=self.batch_size,
        class_mode='binary',
        shuffle=False
      )

      return train_generator, val_generator

    
    
    
    
    

    
    def train(self, train_generator, val_generator, epochs=50):
        """Train the model with callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_deepfake_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Phase 1: Train with frozen base
        print("Phase 1: Training with frozen base model...")
        history1 = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=20,
            callbacks=callbacks
        )
        
        # Phase 2: Fine-tune with unfrozen layers
        print("\nPhase 2: Fine-tuning with unfrozen layers...")
        self.unfreeze_model(num_layers=20)
        
        history2 = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs - 20,
            callbacks=callbacks
        )
        
        # Combine histories
        self.history = {
            'loss': history1.history['loss'] + history2.history['loss'],
            'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
            'val_loss': history1.history['val_loss'] + history2.history['val_loss'],
            'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy']
        }
        
        return self.history
    
    def evaluate(self, test_generator):
        """Evaluate model on test set"""
        results = self.model.evaluate(test_generator)
        print("\nTest Results:")
        print(f"Loss: {results[0]:.4f}")
        print(f"Accuracy: {results[1]:.4f}")
        print(f"Precision: {results[2]:.4f}")
        print(f"Recall: {results[3]:.4f}")
        print(f"AUC: {results[4]:.4f}")
        
        # Get predictions
        test_generator.reset()
        predictions = self.model.predict(test_generator)
        y_pred = (predictions > 0.5).astype(int).flatten()
        y_true = test_generator.classes
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, 
                                   target_names=['Real', 'Fake']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
        
        return results, y_pred, y_true
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        axes[0].plot(self.history['accuracy'], label='Train Accuracy')
        axes[0].plot(self.history['val_accuracy'], label='Val Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Loss plot
        axes[1].plot(self.history['loss'], label='Train Loss')
        axes[1].plot(self.history['val_loss'], label='Val Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
    
    def predict_image(self, image_path):
        """Predict if single image is real or fake"""
        img = tf.keras.preprocessing.image.load_img(
            image_path, 
            target_size=(self.img_size, self.img_size)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, 0)
        img_array = preprocess_input(img_array)
        
        prediction = self.model.predict(img_array, verbose=0)[0][0]
        
        result = "FAKE" if prediction > 0.5 else "REAL"
        confidence = prediction if prediction > 0.5 else 1 - prediction
        
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence * 100:.2f}%")
        
        return result, confidence


# Main execution
if __name__ == "__main__":
    # Initialize detector
    detector = DeepfakeDetector(img_size=224, batch_size=16)
    
    # Create model
    model = detector.create_model()
    print(model.summary())
    
    # Prepare data
    train_dir = 'dataset/train'
    val_dir = 'dataset/validation'
    test_dir = 'dataset/test'
    
    train_gen, val_gen = detector.prepare_data_generators(train_dir, val_dir)
    
    # Create test generator
    
    test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=(detector.img_size, detector.img_size),
        batch_size=detector.batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    # Train model
    history = detector.train(train_gen, val_gen, epochs=30)
    
    # Plot training history
    detector.plot_training_history()
    
    # Evaluate on test set
    results, y_pred, y_true = detector.evaluate(test_gen)
    
    # Save final model
    detector.model.save('deepfake_detector_final.keras')
    print("\nModel saved as 'deepfake_detector_final.keras'")
    
    # Example: Predict single image
    # result, confidence = detector.predict_image('path/to/image.jpg')
