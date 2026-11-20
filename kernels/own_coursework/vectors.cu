#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <cuda.h>

#define RANGE 20.0

// Launch configuration. Override at compile time, e.g.:
//   nvcc -o vectorprog vectors.cu -lm -DBLOCKS=16 -DTHREADS=250
#ifndef BLOCKS
#define BLOCKS 4096
#endif
#ifndef THREADS
#define THREADS 256
#endif

/*** TODO: insert the declaration of the kernel function below this line ***/
__global__ void vecGPU(const float *ad, const float *bd, float *cd, int n);

/**** end of the kernel declaration ***/


int main(int argc, char *argv[]){

	int n = 0; //number of elements in the arrays
	int i;  //loop index
	float *a, *b, *c; // The arrays that will be processed in the host.
	float *temp;  //array in host used in the sequential code.
	float *ad, *bd, *cd; //The arrays that will be processed in the device.
	clock_t start, end; // to meaure the time taken by a specific part of code
	
	if(argc != 2){
		printf("usage:  ./vectorprog n\n");
		printf("n = number of elements in each vector\n");
		exit(1);
		}
		
	n = atoi(argv[1]);
	printf("Each vector will have %d elements\n", n);
	
	
	//Allocating the arrays in the host
	
	if( !(a = (float *)malloc(n*sizeof(float))) )
	{
	   printf("Error allocating array a\n");
	   exit(1);
	}
	
	if( !(b = (float *)malloc(n*sizeof(float))) )
	{
	   printf("Error allocating array b\n");
	   exit(1);
	}
	
	if( !(c = (float *)malloc(n*sizeof(float))) )
	{
	   printf("Error allocating array c\n");
	   exit(1);
	}
	
	if( !(temp = (float *)malloc(n*sizeof(float))) )
	{
	   printf("Error allocating array temp\n");
	   exit(1);
	}
	
	//Fill out the arrays with random numbers between 1.0 and RANGE;
	srand((unsigned int)time(NULL));
	for (i = 0; i < n;  i++){
        a[i] = ((float)rand()/(float)(RAND_MAX)) * RANGE;
		a[i]++;
		b[i] = ((float)rand()/(float)(RAND_MAX)) * RANGE;
		b[i]++;
	}
	
    //The sequential part
	start = clock();
	for(i = 0; i < n; i++)
		temp[i] = a[i] / b[i];
	end = clock();
	printf("Total time taken by the sequential part = %lf\n", (double)(end - start) / CLOCKS_PER_SEC);

    /******************  The start GPU part: Do not modify anything in main() above this line  ************/
	//The GPU part
	
	/* TODO: in this part you need to do the following:
		1. allocate ad, bd, and cd in the device
		2. send a, b, and c to the device  
		*/
		size_t size = (size_t)n * sizeof(float);
		if (cudaMalloc((void **)&ad, size) != cudaSuccess ||
		    cudaMalloc((void **)&bd, size) != cudaSuccess ||
		    cudaMalloc((void **)&cd, size) != cudaSuccess) {
			printf("Error allocating arrays in the device (out of memory?)\n");
			exit(1);
		}
		cudaMemcpy(ad, a, size, cudaMemcpyHostToDevice);
		cudaMemcpy(bd, b, size, cudaMemcpyHostToDevice);
		cudaMemcpy(cd, c, size, cudaMemcpyHostToDevice);

		// Warm-up: the first CUDA launch pays a one-time initialization cost
		vecGPU<<<BLOCKS, THREADS>>>(ad, bd, cd, n);
		cudaDeviceSynchronize();

		start = clock();
		
	/* TODO: 	
		3. write the kernel, call it: vecGPU
		4. call the kernel (the kernel itself will be written at the comment at the end of this file), 
		   you need to decide about the number of threads, blocks, etc and their geometry.
		*/
		vecGPU<<<BLOCKS, THREADS>>>(ad, bd, cd, n);
		cudaDeviceSynchronize(); // launches are asynchronous: wait before stopping the clock
		end = clock();
	/* TODO: 
		5. bring the cd array back from the device and store it in c array (declared earlier in main)
		6. free ad, bd, and cd
	*/
	cudaMemcpy(c, cd, size, cudaMemcpyDeviceToHost);
	cudaFree(ad); cudaFree(bd); cudaFree(cd);
	
	
	printf("Total time taken by the GPU part = %lf\n", (double)(end - start) / CLOCKS_PER_SEC);
	/******************  The end of the GPU part: Do not modify anything in main() below this line  ************/
	
	//checking the correctness of the GPU part
	for(i = 0; i < n; i++)
	  if( fabs(temp[i] - c[i]) >= 0.009) //compare up to the second degit in floating point
		printf("Element %d in the result array does not match the sequential version\n", i);
		
	// Free the arrays in the host
	free(a); free(b); free(c); free(temp);

	return 0;
}


/**** TODO: Write the kernel itself below this line *****/
// Grid-stride loop: works for any (blocks, threads) configuration and any n;
// each thread processes elements i, i+stride, i+2*stride, ...
__global__ void vecGPU(const float *ad, const float *bd, float *cd, int n){
	int stride = gridDim.x * blockDim.x;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
		cd[i] = ad[i] / bd[i];
}
