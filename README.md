# Nested_Contour_FD_based_Object_Recognition

Nested contours and Fourier shape descriptors for object detection and recognition.

Project page, implementation details, and results:
https://bassamarshad.github.io/Nested_Contour_FD_based_Object_Recognition/

## Contents

This `core` branch contains the source and Visual Studio project files needed to build the application:

- `Nested_FD_Test_3/Nested_FD_Test.sln`
- `Nested_FD_Test_3/Nested_FD1/Nested_FD1.vcxproj`
- `Nested_FD_Test_3/Nested_FD1/Source.cpp` and the local headers
- A sample input image, `stop1.jpg`
- Small model description files under `Models/`

Large descriptor datasets (`*.yml`), generated result images, sample galleries, and build artifacts are intentionally excluded from this branch. The original data and results remain available on the `master` branch and the project page.

## Build and run

1. Install OpenCV 3.1 with CUDA support and set the `OPENCV_CUDA_DIR` environment variable used by the project.
2. Open `Nested_FD_Test_3/Nested_FD_Test.sln` in Visual Studio and build the `Nested_FD1` project.
3. Run the executable from `Nested_FD_Test_3/Nested_FD1`. The default input is `stop1.jpg`, and labeled and analysis images are written to `FinalOutModels/`.
