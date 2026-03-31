
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <stdio.h>

const int TILE_WIDTH = 16;

cudaError_t applyFiniteDifferenceCUDA(cv::Mat gridX_out, cv::Mat gridY_out, const float* grid_in, int width, int height, const size_t size);
// Kernel para aplicar el stencil de 5 puntos (promedio de vecinos)
// Cada hilo calcula un punto de la grid de salida.
__global__ void stencil_2d_kernel(float* gridX_out,float* gridY_out, const float* grid_in, int width, int height) {
    // Calcular la coordenada (x, y) global para este hilo
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Los hilos en los bordes no hacen nada, ya que no tienen todos los vecinos.
    // (Esta es la condición de contorno más simple, llamada "Dirichlet con valor 0")
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        // Coordenadas del punto actual y sus vecinos en la grid de entrada
        int current_pos = y * width + x;
        //int north_pos = (y - 1) * width + x;
        int south_pos = (y + 1) * width + x;
        int west_pos = y * width + (x - 1);
        //int east_pos = y * width + (x + 1);

        // Leer los valores de los vecinos desde la memoria global
        float current_val = grid_in[current_pos];
        //float north_val = grid_in[north_pos];
        float south_val = grid_in[south_pos];
        float west_val = grid_in[west_pos];
        //float east_val = grid_in[east_pos];
        // Calcular el promedio y escribirlo en la grid de salida
        gridX_out[current_pos] = (west_val - current_val) * 0.5f;
        gridY_out[current_pos] = (south_val - current_val) * 0.5f;
    }
}


int main()
{
    // Leer la imagen en un objeto Mat (Matriz)
    cv::Mat imagen = cv::imread("dragon.png", cv::IMREAD_COLOR);
    if (imagen.empty()) {
        std::cerr << "No se pudo leer la imagen." << std::endl;
        return 1;
    }
    // 1. Convertir la imagen a blanco y negro (escala de grises)
    cv::Mat imagen_gris;
    cv::Mat imagen_flotante;
    cv::cvtColor(imagen, imagen_gris, cv::COLOR_BGR2GRAY);
    imagen_gris.convertTo(imagen_flotante, CV_32F, 1.0 / 255.0);
    // 2. Crear ventana y mostrar
    cv::namedWindow("Ventana Principal", cv::WINDOW_AUTOSIZE);
    cv::imshow("Ventana Principal", imagen_gris);

    // 3. Esperar a que se pulse una tecla
    cv::waitKey(0);

    // 4. Cerrar y destruir ventanas
    cv::destroyAllWindows();
    const size_t size = imagen_flotante.rows * imagen_flotante.cols * imagen_flotante.elemSize();
    const int NUM_ITERATIONS = 3;
    cv::Mat gridX_out(imagen_flotante.rows, imagen_flotante.cols, CV_32FC1);
    cv::Mat gridY_out(imagen_flotante.rows, imagen_flotante.cols, CV_32FC1);
    // El ancho (width) son las columnas, el alto (height) son las filas
    cudaError_t status = applyFiniteDifferenceCUDA(gridX_out, gridY_out, (float*)imagen_flotante.data, imagen_flotante.cols, imagen_flotante.rows, size);
    if (status != cudaSuccess) {
        fprintf(stderr, "El Descenso de Gradiente fallo!\n");
        return 1;
    }
    cudaDeviceReset();
    cv::Mat imagenX_final_8bits;
    cv::Mat imagenY_final_8bits;
    gridX_out.convertTo(imagenX_final_8bits, CV_8UC1, 255.0, 128.0);
    gridY_out.convertTo(imagenY_final_8bits, CV_8UC1, 255.0, 128.0);
    cv::imshow("Gradiente X", imagenX_final_8bits);
    cv::imshow("Gradiente Y", imagenY_final_8bits);
    cv::waitKey(0);
    return 0;
}


cudaError_t applyFiniteDifferenceCUDA(cv::Mat gridX_out, cv::Mat gridY_out, const float* grid_in, int width, int height, const size_t size)
{   
    cudaError_t status;
    status = cudaSetDevice(0);
    if (status != cudaSuccess) goto Error;
    float* d_gridX_out=nullptr;
    float* d_gridY_out=nullptr;
    float* d_grid_in=nullptr;
    status= cudaMalloc((void**) & d_grid_in, size);
    if (status != cudaSuccess) goto Error;
    status = cudaMalloc((void**)&d_gridX_out, size);
    if (status != cudaSuccess) goto Error;
    status = cudaMalloc((void**)&d_gridY_out, size);
    if (status != cudaSuccess) goto Error;

    status = cudaMemcpy(d_grid_in, grid_in, size, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) goto Error;

    
    status = cudaMemset(d_gridX_out, 0, size);
    if (status != cudaSuccess) goto Error;

    status = cudaMemset(d_gridY_out, 0, size);
    if (status != cudaSuccess) goto Error;

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 numBlocks((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);
    stencil_2d_kernel << <numBlocks, threadsPerBlock >> > (d_gridX_out, d_gridY_out, d_grid_in, width, height);
    status = cudaGetLastError();
    if (status != cudaSuccess) goto Error;

    // Una sola sincronización es suficiente
    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto Error;

    status = cudaMemcpy(gridX_out.data, d_gridX_out, size, cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) goto Error;
    status = cudaMemcpy(gridY_out.data, d_gridY_out, size, cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) goto Error;
Error:
    cudaFree(d_grid_in);
    cudaFree(d_gridX_out);
    cudaFree(d_gridY_out);
    return status;
}