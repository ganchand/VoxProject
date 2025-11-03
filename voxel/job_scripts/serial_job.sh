#!/bin/bash
######## Job Name: Sample_Job ########
#SBATCH -J Sample_Job_Serial
######## Job Output File: Sample_Job_Serial.oJOBID ########
#SBATCH -o Sample_Job_Serial.o%j
######## Job Error File: Sample_Job_Serial.eJOBID ########
#SBATCH -e Sample_Job_Serial.e%j
######## Use the free partition ########
#SBATCH --partition=free
######## Number of nodes: 1 ########
#SBATCH -N 1
######## Number of tasks: 1 ########
#SBATCH -n 1
######## Memory per node: 200 MB ########
#SBATCH --mem 200M
######## Walltime: 30 minutes ########
#SBATCH -t 0:30:00

######## Load module environment required for the job ########
module load intel/19.1.0.166
######## Run the job ########

#<SERIAL_JOB_PROGRAM>