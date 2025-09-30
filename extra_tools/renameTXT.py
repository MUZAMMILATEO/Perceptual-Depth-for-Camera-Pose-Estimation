import os
import argparse

def rename_files(folder_path):
    # Get all .txt files in the folder
    txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

    # Sort the files to maintain order
    txt_files.sort()

    # Rename the files sequentially
    for index, file_name in enumerate(txt_files):
        old_file_path = os.path.join(folder_path, file_name)
        new_file_name = f"{index:06d}.txt"
        new_file_path = os.path.join(folder_path, new_file_name)

        os.rename(old_file_path, new_file_path)
        print(f"Renamed: {file_name} -> {new_file_name}")

if __name__ == "__main__":
    # Set up argument parsing
    parser = argparse.ArgumentParser(description="Rename .txt files in a folder sequentially.")
    parser.add_argument("folder", type=str, help="Path to the folder containing .txt files")

    args = parser.parse_args()

    # Call the rename function with the provided folder path
    rename_files(args.folder)
