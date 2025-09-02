import os
import shutil
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext
from safetensors import safe_open
import torch

class LoRASorterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("LoRA Sorter PRO")
        self.root.geometry("600x400")
        self.root.resizable(False, False)
        
        # Стили
        self.style = ttk.Style()
        self.style.configure("TButton", padding=6, font=('Arial', 10))
        self.style.configure("TLabel", font=('Arial', 10))
        
        # Верхняя панель
        top_frame = ttk.Frame(root, padding="20")
        top_frame.pack(fill="x")
        
        ttk.Label(top_frame, text="Папка с LoRA:", font=('Arial', 10, 'bold')).pack(anchor="w", pady=(0, 5))
        
        path_frame = ttk.Frame(top_frame)
        path_frame.pack(fill="x", pady=(0, 10))
        
        self.path_var = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_var, width=50).pack(side="left", fill="x", expand=True)
        ttk.Button(path_frame, text="...", width=3, command=self.browse_folder).pack(side="right", padx=(5, 0))
        
        # Кнопки
        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(fill="x", pady=10)
        
        self.sort_btn = ttk.Button(btn_frame, text="Сортировать LoRA", command=self.start_sorting)
        self.sort_btn.pack(side="left", expand=True)
        
        # Прогресс-бар
        self.progress = ttk.Progressbar(root, orient="horizontal", mode="determinate", length=560)
        self.progress.pack(pady=(0, 10), padx=20, fill="x")
        
        # Лог
        log_frame = ttk.LabelFrame(root, text="Лог операций", padding=10)
        log_frame.pack(padx=20, pady=(0, 20), fill="both", expand=True)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, height=10, font=('Consolas', 9))
        self.log_text.pack(fill="both", expand=True)
        self.log_text.config(state=tk.DISABLED)
        
        # Инициализация
        self.add_log("Готов к работе. Выберите папку с LoRA и нажмите 'Сортировать LoRA'")
    
    def add_log(self, message):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
    
    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.path_var.set(folder)
    
    def detect_lora_architecture(self, file_path):
        try:
            with safe_open(file_path, framework="pt") as f:
                keys = list(f.keys())
        except:
            try:
                state_dict = torch.load(file_path, map_location="cpu")
                keys = list(state_dict.keys())
            except Exception as e:
                self.add_log(f"⚠️ Пропущен: {os.path.basename(file_path)} (ошибка чтения)")
                return "unknown"
        
        if any("transformer_single" in k for k in keys) or any("flux" in k.lower() for k in keys):
            return "flux"
        elif any("te_text_model" in k for k in keys):
            return "sdxl"
        elif any("lora_unet" in k for k in keys):
            return "sd15"
        else:
            return "unknown"
    
    def sort_loras(self):
        folder_path = self.path_var.get()
        if not os.path.isdir(folder_path):
            self.add_log("❌ Ошибка: Укажите корректную папку!")
            return False
        
        # Создаем подпапки
        for subdir in ["SD15", "SDXL", "FLUX", "Unknown"]:
            os.makedirs(os.path.join(folder_path, subdir), exist_ok=True)
        
        # Получаем список файлов
        files = [
            f for f in os.listdir(folder_path) 
            if f.lower().endswith((".safetensors", ".pt", ".bin")) 
            and os.path.isfile(os.path.join(folder_path, f))
        ]
        
        if not files:
            self.add_log("❌ Нет подходящих файлов для сортировки!")
            return False
        
        self.progress["maximum"] = len(files)
        self.progress["value"] = 0
        
        # Обрабатываем файлы
        for i, filename in enumerate(files):
            file_path = os.path.join(folder_path, filename)
            arch = self.detect_lora_architecture(file_path)
            
            # Определяем целевую папку
            if arch == "sd15":
                target = "SD15"
            elif arch == "sdxl":
                target = "SDXL"
            elif arch == "flux":
                target = "FLUX"
            else:
                target = "Unknown"
            
            # Перемещаем файл
            target_path = os.path.join(folder_path, target, filename)
            try:
                shutil.move(file_path, target_path)
                self.add_log(f"✅ {filename} → /{target}")
            except Exception as e:
                self.add_log(f"❌ {filename} не перемещен: {str(e)}")
            
            # Обновляем прогресс
            self.progress["value"] = i + 1
            self.root.update_idletasks()
        
        self.add_log("\n✨ Сортировка завершена!")
        return True
    
    def start_sorting(self):
        if not self.path_var.get():
            self.add_log("❌ Укажите папку с LoRA!")
            return
        
        self.sort_btn.config(state="disabled")
        self.add_log("="*50)
        self.add_log("Запущена сортировка...")
        
        try:
            success = self.sort_loras()
        finally:
            self.sort_btn.config(state="normal")
        
        if success:
            self.add_log("✅ Все операции завершены")
        else:
            self.add_log("⚠️ Сортировка не выполнена")

if __name__ == "__main__":
    root = tk.Tk()
    app = LoRASorterApp(root)
    root.mainloop()
