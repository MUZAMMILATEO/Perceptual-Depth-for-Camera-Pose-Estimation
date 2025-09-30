import os
import glob

def delete_identifier_files(folder_path):
    # Create the pattern for files ending with ".Identifier" in the specified folder.
    pattern = os.path.join(folder_path, '*.Identifier')
    files = glob.glob(pattern)
    
    if not files:
        print("No .Identifier files found in the folder.")
    else:
        for file in files:
            try:
                os.remove(file)
                print(f"Deleted: {file}")
            except Exception as e:
                print(f"Error deleting {file}: {e}")

if __name__ == "__main__":
    folder_path = input("Enter the folder path: ").strip()
    
    if os.path.isdir(folder_path):
        delete_identifier_files(folder_path)
    else:
        print("The path provided is not a valid directory.")
