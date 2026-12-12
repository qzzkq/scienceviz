# Vision

**Name:** Distributed simulation of the cosmic web

## Introduction

On the largest scales the Universe looks like a foam: matter is gathered into filaments and dense clusters separated by huge voids. This structure, known as the cosmic web, grew out of an almost uniform early Universe under gravity and the expansion of space. The process cannot be solved on paper, so it is studied with numerical simulations. Our project is a simulator that reproduces this growth: it takes a cube of nearly uniform matter hundreds of megaparsecs across, computes billions of years of its evolution, and shows how the web forms.

## Relevance

Last year our team built an N-body simulator. It works well for planetary systems and galaxies, but it cannot be scaled further: every body interacts with every other body, so the computation cannot be split between several machines, and real-time rendering stops being smooth on large data. Simulations of the Universe at a useful resolution do not fit into the memory and time of a single computer, which makes them a natural task for distributed computing. Existing scientific codes solve this problem, but they are large and hide the distribution inside ready-made frameworks. We propose a small and transparent simulator in which the splitting of space and the exchange between machines are written by us and measured step by step. This makes the project a real physical case for learning how to distribute a computation, connect computers into a network and find out where the time is spent.

## Goal

We aim to implement a distributed simulator of the large-scale structure of the Universe in C++. Matter will be described as a gas on a three-dimensional grid: density flows between neighbouring cells under gravity, in coordinates that expand together with space. The cube will be divided between at least three machines that exchange boundary layers of cells on every step, first on CPUs and then on GPUs as early as possible. The main focus will be on the distributed part: we will measure how the computation speeds up as machines are added and how much time goes to computing and how much to network exchange. The result will be rendered offline into a video of a camera flying through the cube, and the structure of filaments and voids will be compared with reference scientific simulations to confirm that the physics is correct.
