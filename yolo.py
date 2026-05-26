import cv2
import pytesseract
import re
import numpy as np
from enchant import Dict
#from collections import defaultdict
import tkinter as tk
from tkinter import ttk
import webbrowser
import os
import pyttsx3
import threading

# Set the path to tesseract executable if needed (Windows users might need this)
pytesseract.pytesseract.tesseract_cmd = r'C:\Users\joe\Desktop\YOLO\Tesseract-OCR\tesseract.exe'
#pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
class TrackedWord:
    def __init__(self, word, x, y, w, h, id):
        self.word = word
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.id = id
        self.last_seen = 0

def is_english_word(word, dictionary):
    if not word or len(word) < 3:
        return False
    if not re.match(r'^[a-zA-Z]+$', word):
        return False
    if not dictionary.check(word):
        return False
    if len(word) <= 3 and not dictionary.check(word.lower()):
        return False
    return True

def match_words(prev_words, new_detections):
    tracked_words = []
    used_indices = set()
    
    for prev in prev_words:
        min_dist = float('inf')
        best_match = None
        best_idx = -1
        
        for i, det in enumerate(new_detections):
            if i in used_indices:
                continue
                
            dist = np.sqrt((prev.x - det['x'])**2 + (prev.y - det['y'])**2)
            if dist < min_dist and dist < 50:
                min_dist = dist
                best_match = det
                best_idx = i
        
        if best_match:
            tracked_words.append(TrackedWord(
                best_match['word'], best_match['x'], best_match['y'],
                best_match['w'], best_match['h'], prev.id
            ))
            used_indices.add(best_idx)
        else:
            if prev.last_seen < 5:
                prev.last_seen += 1
                tracked_words.append(prev)
    
    new_id = max([w.id for w in prev_words] + [-1]) + 1
    for i, det in enumerate(new_detections):
        if i not in used_indices:
            tracked_words.append(TrackedWord(
                det['word'], det['x'], det['y'], det['w'], det['h'], new_id
            ))
    
    return tracked_words

def process_frame(frame, prev_words, dictionary, word_history):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=2.0, beta=10)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 15, 5)
    kernel = np.ones((2,2), np.uint8)
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    boxes = pytesseract.image_to_data(gray, config=custom_config, output_type=pytesseract.Output.DICT)
    
    new_detections = []
    n_boxes = len(boxes['text'])
    for i in range(n_boxes):
        if int(boxes['conf'][i]) > 70:
            word = boxes['text'][i].strip().lower()
            if word and is_english_word(word, dictionary):
                new_detections.append({
                    'word': word,
                    'x': boxes['left'][i],
                    'y': boxes['top'][i],
                    'w': boxes['width'][i],
                    'h': boxes['height'][i]
                })
    
    tracked_words = match_words(prev_words, new_detections)
    
    english_words = []
    for word_obj in tracked_words:
        cv2.rectangle(frame, (word_obj.x, word_obj.y),
                     (word_obj.x + word_obj.w, word_obj.y + word_obj.h),
                     (0, 255, 0), 2)
        label = f"{word_obj.word} (ID: {word_obj.id})"
        cv2.putText(frame, label, (word_obj.x, word_obj.y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if word_obj.last_seen == 0:
            if word_obj.word not in word_history:
                word_history.append(word_obj.word)
            english_words.append(word_obj.word)
    
    return english_words, frame, tracked_words

def save_words(word_history):
    try:
        with open("detected_words.txt", "w") as f:
            for word in word_history:
                f.write(f"{word}\n")
        print("Words saved to detected_words.txt")
    except Exception as e:
        print(f"Error saving detected words: {e}")


def open_url(word, clicked_words):
    url = f"https://dictionary.cambridge.org/dictionary/english-chinese-traditional/{word}"
    webbrowser.open(url)
    if word not in clicked_words:
        clicked_words.append(word)

def speak_word(word):
    engine = pyttsx3.init()
    engine.say(word)
    engine.runAndWait()

def create_word_window(word_history, clicked_words):
    root = tk.Tk()
    root.title("Detected English Vocabulary")
    
    frame = ttk.Frame(root, padding="10")
    frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
    
    def update_list():
        for widget in frame.winfo_children():
            widget.destroy()
        
        for i, word in enumerate(word_history):
            lbl = ttk.Label(frame, text=f"{i+1}. {word}", foreground="blue", cursor="hand2")
            lbl.grid(row=i, column=0, sticky=tk.W, pady=2)
            lbl.bind("<Button-1>", lambda e, w=word: open_url(w, clicked_words))
            
            btn = ttk.Button(frame, text="Speak", command=lambda w=word: speak_word(w))
            btn.grid(row=i, column=1, padx=5, pady=2)
        
        root.after(1000, update_list)  # Update every second    
    update_list()
    root.mainloop()

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    dictionary = Dict("en_US")
    tracked_words = []
    word_history = []  # Start with an empty list each time
    clicked_words = []  # List to store clicked words
    
    print("Press 'q' to quit webcam feed")
    #print("Processing may be slower due to high-accuracy tracking")
    
    # Start Tkinter window in a separate thread
    threading.Thread(target=create_word_window, args=(word_history, clicked_words), daemon=True).start()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Can't receive frame")
                break
                
            english_words, processed_frame, tracked_words = process_frame(
                frame.copy(), tracked_words, dictionary, word_history
            )
            
            cv2.imshow('Webcam Feed with Tracking', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Save both detected and clicked words before exiting
        save_words(word_history)
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
